/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/CudfBuiltInPlanNodes.h"
#include "velox/experimental/cudf/exec/CudfPlanNode.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"
#include "velox/experimental/cudf/tests/utils/CudfPlanBuilder.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#include <folly/ScopeGuard.h>

#include <unordered_set>

namespace facebook::velox::cudf_velox::test {
namespace {

using ::facebook::velox::exec::test::AssertQueryBuilder;
using ::facebook::velox::exec::test::PlanBuilder;

// Rewrites plans that read through the cuDF Hive connector.
class PlanRewriterHiveTest
    : public cudf_velox::exec::test::CudfHiveConnectorTestBase {
 protected:
  // A scan the cuDF data source turns down reads with the CPU Parquet reader.
  static void SetUpTestCase() {
    CudfHiveConnectorTestBase::SetUpTestCase();
    parquet::registerParquetReaderFactory();
  }

  static void TearDownTestCase() {
    parquet::unregisterParquetReaderFactory();
    CudfHiveConnectorTestBase::TearDownTestCase();
  }

  void SetUp() override {
    savedDriverAdapter_ = CudfConfig::getInstance().driverAdapterEnabled;
    CudfConfig::getInstance().driverAdapterEnabled = false;
    CudfHiveConnectorTestBase::SetUp();
    queryCtx_ = core::QueryCtx::create(executor_.get());
  }

  void TearDown() override {
    queryCtx_.reset();
    CudfHiveConnectorTestBase::TearDown();
    CudfConfig::getInstance().driverAdapterEnabled = savedDriverAdapter_;
  }

  // The session that each test rewrites and runs its plans with.
  std::shared_ptr<core::QueryCtx> queryCtx_;

 private:
  bool savedDriverAdapter_;
};

TEST_F(PlanRewriterHiveTest, gpuScan) {
  auto rowType = ROW({"c0", "c1"}, BIGINT());
  auto vectors = makeVectors(rowType, 4, 1'000);
  auto file = common::testutil::TempFilePath::create();
  writeToFile(file->getPath(), vectors);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(
                      ::facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .filter("c0 > 0")
                  .singleAggregation({}, {"count(c0)", "min(c1)", "max(c1)"})
                  .planNode();
  auto cudfPlan = rewriteToCudfPlan(plan, queryCtx_);
  ASSERT_TRUE(cudfPlan->is<CudfToVeloxNode>());
  auto aggregation = cudfPlan->sources()[0];
  ASSERT_TRUE(aggregation->is<CudfAggregationNode>());
  auto filter = aggregation->sources()[0];
  ASSERT_TRUE(filter->is<CudfFilterProjectNode>());
  EXPECT_TRUE(filter->sources()[0]->is<core::TableScanNode>());

  auto task = ::facebook::velox::exec::test::AssertQueryBuilder(
                  cudfPlan, duckDbQueryRunner_)
                  .queryCtx(queryCtx_)
                  .splits(makeCudfHiveConnectorSplits({file}))
                  .assertResults(
                      "SELECT count(c0), min(c1), max(c1) FROM tmp "
                      "WHERE c0 > 0");
  std::unordered_set<std::string> operators;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      operators.insert(op.operatorType);
    }
  }
  EXPECT_FALSE(operators.contains("CudfFromVelox"));
  EXPECT_TRUE(operators.contains("CudfFilterProject"));
  EXPECT_TRUE(operators.contains("CudfReduceSINGLE"));
}

// The lookup side of an index lookup join is not a pipeline: the join reads
// the table handle of that scan. The rewriter leaves the scan as it is, even
// when the scan would run on the GPU by itself.
TEST_F(PlanRewriterHiveTest, indexLookupSource) {
  auto lookupType = ROW({"u0", "u1"}, BIGINT());
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto lookupScan = std::dynamic_pointer_cast<const core::TableScanNode>(
      PlanBuilder(ids, pool_.get())
          .startTableScan()
          .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
          .outputType(lookupType)
          .dataColumns(lookupType)
          .indexColumns({"u0"})
          .assignments(
              ::facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(lookupType))
          .endTableScan()
          .planNode());
  ASSERT_NE(lookupScan, nullptr);
  ASSERT_TRUE(rewriteToCudfPlan(lookupScan, queryCtx_)->is<CudfToVeloxNode>());

  auto plan =
      PlanBuilder(ids, pool_.get())
          .values(makeVectors(ROW({"c0", "c1"}, BIGINT()), 1, 10))
          .project({"c0 + 1 AS k", "c1"})
          .indexLookupJoin(
              {"k"}, {"u0"}, lookupScan, {}, "", false, {"k", "c1", "u1"})
          .planNode();
  // The join itself has no cuDF plan node.
  auto cudfPlan = rewriteToCudfPlan(
      plan,
      core::QueryCtx::create(
          nullptr,
          core::QueryConfig({{CudfConfig::kCudfAllowCpuFallback, "true"}})));
  const auto* join = cudfPlan->as<core::IndexLookupJoinNode>();
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->lookupSource(), lookupScan);
  ASSERT_TRUE(join->sources()[0]->is<CudfToVeloxNode>());
  EXPECT_TRUE(join->sources()[0]->sources()[0]->is<CudfFilterProjectNode>());
}

// The join evaluates the remaining filter of its lookup table on the CPU, so
// a filter the cuDF data source cannot fold under legacy_cast does not stop
// the rewrite. The same scan as a pipeline of its own is rejected.
TEST_F(PlanRewriterHiveTest, indexLookupLegacyCast) {
  auto lookupType = ROW({{"u0", BIGINT()}, {"u1", VARCHAR()}});
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto lookupScan = std::dynamic_pointer_cast<const core::TableScanNode>(
      PlanBuilder(ids, pool_.get())
          .startTableScan()
          .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
          .outputType(lookupType)
          .dataColumns(lookupType)
          .indexColumns({"u0"})
          .assignments(
              ::facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(lookupType))
          .remainingFilter("u0 = 1 or u1 = cast(10000000.0 as varchar)")
          .endTableScan()
          .planNode());
  ASSERT_NE(lookupScan, nullptr);
  auto queryCtx = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{CudfConfig::kCudfAllowCpuFallback, "true"},
           {core::QueryConfig::kLegacyCast, "true"}}));
  VELOX_ASSERT_THROW(
      rewriteToCudfPlan(lookupScan, queryCtx),
      "Remaining filter with a cast that legacy_cast may change is not supported by the cuDF data source");

  auto plan =
      PlanBuilder(ids, pool_.get())
          .values(makeVectors(ROW({"c0", "c1"}, BIGINT()), 1, 10))
          .project({"c0 + 1 AS k", "c1"})
          .indexLookupJoin(
              {"k"}, {"u0"}, lookupScan, {}, "", false, {"k", "c1", "u1"})
          .planNode();
  auto cudfPlan = rewriteToCudfPlan(plan, queryCtx);
  const auto* join = cudfPlan->as<core::IndexLookupJoinNode>();
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->lookupSource(), lookupScan);
  EXPECT_TRUE(join->sources()[0]->is<CudfToVeloxNode>());
}

// An application subclass of the join with its own descriptor keeps its
// lookup scan too: the rewriter converts only the probe side.
TEST_F(PlanRewriterHiveTest, indexLookupDescriptor) {
  class CustomIndexLookupJoinNode final : public core::IndexLookupJoinNode {
   public:
    using core::IndexLookupJoinNode::IndexLookupJoinNode;
  };
  class Descriptor final : public CudfPlanNodeDescriptor {
   public:
    bool canHandle(const core::PlanNode& node) const override {
      return dynamic_cast<const CustomIndexLookupJoinNode*>(&node) != nullptr;
    }

    CudfPlanNodeTraits traits(const core::PlanNode&, const core::QueryCtx&)
        const override {
      return {
          {VectorRepresentation::kVelox, VectorRepresentation::kVelox},
          VectorRepresentation::kVelox};
    }

    core::PlanNodePtr withSources(
        const core::PlanNodePtr& node,
        std::vector<core::PlanNodePtr> sources) const override {
      const auto* join = node->as<CustomIndexLookupJoinNode>();
      return std::make_shared<CustomIndexLookupJoinNode>(
          join->id(),
          join->joinType(),
          join->leftKeys(),
          join->rightKeys(),
          join->joinConditions(),
          join->filter(),
          join->hasMarker(),
          sources[0],
          std::dynamic_pointer_cast<const core::TableScanNode>(sources[1]),
          join->outputType());
    }
  };
  registerCudfPlanNodeDescriptor(
      "index-lookup-test", std::make_shared<Descriptor>());
  SCOPE_EXIT {
    unregisterCudfPlanNodeDescriptor("index-lookup-test");
  };

  auto lookupType = ROW({{"u0", BIGINT()}, {"u1", VARCHAR()}});
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto lookupScan = std::dynamic_pointer_cast<const core::TableScanNode>(
      PlanBuilder(ids, pool_.get())
          .startTableScan()
          .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
          .outputType(lookupType)
          .dataColumns(lookupType)
          .indexColumns({"u0"})
          .assignments(
              ::facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(lookupType))
          .remainingFilter("u0 = 1 or u1 = cast(10000000.0 as varchar)")
          .endTableScan()
          .planNode());
  ASSERT_NE(lookupScan, nullptr);
  auto plan =
      PlanBuilder(ids, pool_.get())
          .values(makeVectors(ROW({"c0", "c1"}, BIGINT()), 1, 10))
          .project({"c0 + 1 AS k", "c1"})
          .indexLookupJoin(
              {"k"}, {"u0"}, lookupScan, {}, "", false, {"k", "c1", "u1"})
          .planNode();
  const auto* coreJoin = plan->as<core::IndexLookupJoinNode>();
  auto custom = std::make_shared<CustomIndexLookupJoinNode>(
      coreJoin->id(),
      coreJoin->joinType(),
      coreJoin->leftKeys(),
      coreJoin->rightKeys(),
      coreJoin->joinConditions(),
      coreJoin->filter(),
      coreJoin->hasMarker(),
      coreJoin->sources()[0],
      lookupScan,
      coreJoin->outputType());

  auto cudfPlan = rewriteToCudfPlan(
      custom,
      core::QueryCtx::create(
          nullptr,
          core::QueryConfig(
              {{CudfConfig::kCudfAllowCpuFallback, "true"},
               {core::QueryConfig::kLegacyCast, "true"}})));
  const auto* join = cudfPlan->as<CustomIndexLookupJoinNode>();
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->lookupSource(), lookupScan);
  ASSERT_TRUE(join->sources()[0]->is<CudfToVeloxNode>());
  EXPECT_TRUE(join->sources()[0]->sources()[0]->is<CudfFilterProjectNode>());
}

// The cuDF data source cannot fold a remaining filter with a cast that
// legacy_cast changes, so a scan it would read is rejected whether or not CPU
// fallback is allowed. A scan it cannot read anyway, here for a MAP column,
// stays on the CPU.
TEST_F(PlanRewriterHiveTest, scanLegacyCast) {
  auto scan = [&](const RowTypePtr& rowType) {
    return PlanBuilder(pool_.get())
        .startTableScan()
        .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
        .outputType(rowType)
        .dataColumns(rowType)
        .assignments(
            ::facebook::velox::exec::test::HiveConnectorTestBase::
                allRegularColumns(rowType))
        .remainingFilter("c0 = 1 or c1 = cast(10000000.0 as varchar)")
        .endTableScan()
        .planNode();
  };
  for (const auto* allowCpuFallback : {"true", "false"}) {
    SCOPED_TRACE(allowCpuFallback);
    auto queryCtx = core::QueryCtx::create(
        nullptr,
        core::QueryConfig(
            {{CudfConfig::kCudfAllowCpuFallback, allowCpuFallback},
             {core::QueryConfig::kLegacyCast, "true"}}));
    VELOX_ASSERT_THROW(
        rewriteToCudfPlan(
            scan(ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}})), queryCtx),
        "Remaining filter with a cast that legacy_cast may change is not supported by the cuDF data source");
  }

  auto queryCtx = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{CudfConfig::kCudfAllowCpuFallback, "true"},
           {core::QueryConfig::kLegacyCast, "true"}}));
  auto mapScan = scan(ROW(
      {{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", MAP(BIGINT(), BIGINT())}}));
  EXPECT_EQ(rewriteToCudfPlan(mapScan, queryCtx), mapScan);
}

// A right or full join emits the build rows that no probe row matched. With a
// grouped probe and an ungrouped build, every split group would emit them
// again, so the task refuses such a join, as it does for a core hash join.
TEST_F(PlanRewriterHiveTest, mixedGroupedExecution) {
  auto rowType = ROW({"c0", "c1"}, BIGINT());
  auto file = common::testutil::TempFilePath::create();
  writeToFile(file->getPath(), makeVectors(rowType, 2, 100));

  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto scan = [&](core::PlanNodeId& scanId) {
    return PlanBuilder(ids, pool_.get())
        .startTableScan()
        .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
        .outputType(rowType)
        .dataColumns(rowType)
        .assignments(
            ::facebook::velox::exec::test::HiveConnectorTestBase::
                allRegularColumns(rowType))
        .endTableScan()
        .capturePlanNodeId(scanId);
  };

  // Runs the join with two split groups on the probe side and an ungrouped
  // build side, and returns the number of rows.
  auto numJoinedRows = [&](core::JoinType joinType) {
    core::PlanNodeId probeScanId;
    core::PlanNodeId buildScanId;
    auto plan =
        scan(probeScanId)
            .hashJoin(
                {"c0"},
                {"u0"},
                scan(buildScanId).project({"c0 AS u0", "c1 AS u1"}).planNode(),
                "",
                {"c0", "u1"},
                joinType)
            .planNode();
    auto cudfPlan = rewriteToCudfPlan(plan, queryCtx_);
    EXPECT_TRUE(cudfPlan->sources()[0]->is<CudfHashJoinNode>());

    constexpr int32_t kNumSplitGroups{2};
    std::vector<::facebook::velox::exec::Split> probeSplits;
    for (int32_t group = 0; group < kNumSplitGroups; ++group) {
      probeSplits.emplace_back(
          makeCudfHiveConnectorSplit(file->getPath()), group);
    }
    return AssertQueryBuilder(cudfPlan)
        .queryCtx(queryCtx_)
        .splits(probeScanId, std::move(probeSplits))
        .splits(buildScanId, {makeCudfHiveConnectorSplit(file->getPath())})
        .executionStrategy(core::ExecutionStrategy::kGrouped)
        .groupedExecutionLeafNodeIds({probeScanId})
        .numSplitGroups(kNumSplitGroups)
        .numConcurrentSplitGroups(1)
        .countResults();
  };

  EXPECT_GT(numJoinedRows(core::JoinType::kInner), 0);
  VELOX_ASSERT_THROW(
      numJoinedRows(core::JoinType::kRight),
      "Hash join currently does not support mixed grouped execution for join type RIGHT");
  VELOX_ASSERT_THROW(
      numJoinedRows(core::JoinType::kFull),
      "Hash join currently does not support mixed grouped execution for join type FULL");
}

TEST_F(PlanRewriterHiveTest, unsupportedRemainingFilter) {
  auto rowType = ROW({"c0", "c1"}, BIGINT());
  auto vectors = makeVectors(rowType, 4, 1'000);
  auto file = common::testutil::TempFilePath::create();
  writeToFile(file->getPath(), vectors);
  createDuckDbTable(vectors);

  // The cuDF data source cannot evaluate to_big_endian_64, so the connector
  // creates the CPU Hive data source for this scan.
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(
                      ::facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .remainingFilter(
                      "to_big_endian_64(c0) <> "
                      "to_big_endian_64(CAST(1 AS BIGINT))")
                  .endTableScan()
                  .singleAggregation({}, {"count(c0)", "min(c1)", "max(c1)"})
                  .planNode();

  // The fixture disables CPU fallback, and this scan needs it.
  VELOX_ASSERT_USER_THROW(
      rewriteToCudfPlan(plan, queryCtx_),
      "CPU fallback is disabled for unsupported plan node: TableScan (0): TableScan is not read on the GPU: Remaining filter is not supported by cuDF");
  queryCtx_ = core::QueryCtx::create(
      executor_.get(),
      core::QueryConfig({{CudfConfig::kCudfAllowCpuFallback, "true"}}));

  auto cudfPlan = rewriteToCudfPlan(plan, queryCtx_);
  ASSERT_TRUE(cudfPlan->is<CudfToVeloxNode>());
  auto aggregation = cudfPlan->sources()[0];
  ASSERT_TRUE(aggregation->is<CudfAggregationNode>());
  auto conversion = aggregation->sources()[0];
  ASSERT_TRUE(conversion->is<CudfFromVeloxNode>());
  EXPECT_TRUE(conversion->sources()[0]->is<core::TableScanNode>());

  ::facebook::velox::exec::test::AssertQueryBuilder(
      cudfPlan, duckDbQueryRunner_)
      .queryCtx(queryCtx_)
      .splits(makeCudfHiveConnectorSplits({file}))
      .assertResults(
          "SELECT count(c0), min(c1), max(c1) FROM tmp WHERE c0 <> 1");
}

// The cuDF connectors read cudf.enabled from the session properties of the
// catalog. The rewriter asks the connector, so it places the scan the way the
// connector reads it.
TEST_F(PlanRewriterHiveTest, catalogCudfDisabled) {
  auto rowType = ROW({"c0", "c1"}, BIGINT());
  auto vectors = makeVectors(rowType, 4, 1'000);
  auto file = common::testutil::TempFilePath::create();
  writeToFile(file->getPath(), vectors);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(
                      ::facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .singleAggregation({}, {"count(c0)", "min(c1)", "max(c1)"})
                  .planNode();
  queryCtx_ = core::QueryCtx::create(
      executor_.get(),
      core::QueryConfig({{CudfConfig::kCudfAllowCpuFallback, "true"}}),
      {{cudf_velox::exec::test::kCudfHiveConnectorId,
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{
                {CudfConfig::kCudfEnabled, "false"}})}});

  auto cudfPlan = rewriteToCudfPlan(plan, queryCtx_);
  ASSERT_TRUE(cudfPlan->is<CudfToVeloxNode>());
  auto aggregation = cudfPlan->sources()[0];
  ASSERT_TRUE(aggregation->is<CudfAggregationNode>());
  auto conversion = aggregation->sources()[0];
  ASSERT_TRUE(conversion->is<CudfFromVeloxNode>());
  EXPECT_TRUE(conversion->sources()[0]->is<core::TableScanNode>());

  ::facebook::velox::exec::test::AssertQueryBuilder(
      cudfPlan, duckDbQueryRunner_)
      .queryCtx(queryCtx_)
      .splits(makeCudfHiveConnectorSplits({file}))
      .assertResults("SELECT count(c0), min(c1), max(c1) FROM tmp");
}

// A query that turns cuDF off has to turn it off for each catalog it reads
// too. The driver adapter raises the same error.
TEST_F(PlanRewriterHiveTest, queryCudfDisabled) {
  auto rowType = ROW({"c0", "c1"}, BIGINT());
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(cudf_velox::exec::test::kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(
                      ::facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .singleAggregation({}, {"count(c0)"})
                  .planNode();
  const auto makeQueryCtx = [&](bool catalogDisabled) {
    std::unordered_map<std::string, std::shared_ptr<config::ConfigBase>>
        connectorConfigs;
    if (catalogDisabled) {
      connectorConfigs.emplace(
          cudf_velox::exec::test::kCudfHiveConnectorId,
          std::make_shared<config::ConfigBase>(
              std::unordered_map<std::string, std::string>{
                  {CudfConfig::kCudfEnabled, "false"}}));
    }
    return core::QueryCtx::create(
        executor_.get(),
        core::QueryConfig({{CudfConfig::kCudfEnabled, "false"}}),
        std::move(connectorConfigs));
  };

  VELOX_ASSERT_USER_THROW(
      rewriteToCudfPlan(plan, makeQueryCtx(false)),
      "cudf.enabled must be false in the connector session properties of each catalog a query reads when cuDF is disabled for the query: test-cudf-hive");

  // With the catalog turned off as well, the plan runs on the CPU as it is.
  EXPECT_EQ(rewriteToCudfPlan(plan, makeQueryCtx(true)), plan);
}

} // namespace
} // namespace facebook::velox::cudf_velox::test
