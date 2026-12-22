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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/connectors/hive/iceberg/CudfIcebergConnector.h"
#include "velox/experimental/cudf/exec/CudfBuiltInPlanNodes.h"
#include "velox/experimental/cudf/exec/CudfPlanNodeDefinitions.h"
#include "velox/experimental/cudf/exec/OperatorAdapters.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/tests/utils/CudfPlanBuilder.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/core/FixedPointPlanNodes.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/functions/prestosql/window/WindowFunctionsRegistration.h"
#include "velox/type/tests/utils/CustomTypesForTesting.h"

#include <folly/ScopeGuard.h>
#include <gmock/gmock.h>

#include <set>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>

namespace facebook::velox::cudf_velox::test {
namespace {

using ::facebook::velox::exec::test::AssertQueryBuilder;
using ::facebook::velox::exec::test::PlanBuilder;

bool containsNode(const core::PlanNodePtr& node, std::string_view name) {
  if (node->name() == name) {
    return true;
  }
  return std::any_of(
      node->sources().begin(), node->sources().end(), [&](const auto& source) {
        return containsNode(source, name);
      });
}

class PlanRewriterTest
    : public ::facebook::velox::exec::test::OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    ::facebook::velox::window::prestosql::registerAllWindowFunctions();
    auto& config = CudfConfig::getInstance();
    savedDriverAdapter_ = config.driverAdapterEnabled;
    savedFallback_ = config.allowCpuFallback;
    savedConcat_ = config.concatOptimizationEnabled;
    config.driverAdapterEnabled = false;
    config.allowCpuFallback = true;
    config.concatOptimizationEnabled = false;
    registerCudf();
    queryCtx_ = core::QueryCtx::create(executor_.get());
    input_ = makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<int64_t>({1, 2, 1, 3}),
         makeFlatVector<int64_t>({10, 20, 30, 40})});
  }

  void TearDown() override {
    unregisterCudf();
    auto& config = CudfConfig::getInstance();
    config.driverAdapterEnabled = savedDriverAdapter_;
    config.allowCpuFallback = savedFallback_;
    config.concatOptimizationEnabled = savedConcat_;
    input_.reset();
    queryCtx_.reset();
    OperatorTestBase::TearDown();
  }

  struct Sample {
    core::PlanNodePtr plan;
    std::string cudfNode;
    std::string gpuOperator;
    // The driver count the task asks for. Above 1 only for plans that return
    // the same rows with any number of drivers.
    int32_t maxDrivers{1};
  };

  std::unordered_map<std::string, Sample> samples() {
    auto values = [&] { return PlanBuilder().values({input_}); };
    auto build = makeRowVector(
        {"u0", "u1"},
        {makeFlatVector<int64_t>({1, 2, 3}),
         makeFlatVector<int64_t>({5, 6, 7})});
    auto hashGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    auto nestedLoopGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    auto hashJoin =
        PlanBuilder(hashGenerator)
            .values({input_})
            .hashJoin(
                {"c0"},
                {"u0"},
                PlanBuilder(hashGenerator).values({build}).planNode(),
                "",
                {"c0", "c1", "u1"})
            .planNode();
    auto nestedLoopJoin =
        PlanBuilder(nestedLoopGenerator)
            .values({input_})
            .nestedLoopJoin(
                PlanBuilder(nestedLoopGenerator).values({build}).planNode(),
                {"c0", "c1", "u0", "u1"})
            .planNode();
    // Every driver of the source pipeline sorts one copy of the input, so the
    // merge has as many sorted streams as there are drivers.
    auto localMerge = PlanBuilder()
                          .values({input_}, /*parallelizable=*/true)
                          .orderBy({"c1"}, true)
                          .localMerge({"c1"})
                          .planNode();
    // Several batches, so that round robin sends rows to more than one
    // consumer. The partial and final steps give the same sums however the
    // rows are spread.
    auto localPartition = PlanBuilder()
                              .values({input_, input_, input_})
                              .project({"c0", "c1"})
                              .localPartitionRoundRobin()
                              .partialAggregation({"c0"}, {"sum(c1)"})
                              .localGather()
                              .finalAggregation()
                              .planNode();
    auto single = makeRowVector({"c0"}, {makeFlatVector<int64_t>({42})});
    return {
        {"FilterProject",
         {values().filter("c0 > 1").project({"c0", "c1 + 1 AS x"}).planNode(),
          "CudfFilterProject",
          "CudfFilterProject"}},
        {"Aggregation",
         {values().singleAggregation({"c0"}, {"sum(c1)"}).planNode(),
          "CudfAggregation",
          "CudfGroupbySINGLE"}},
        {"HashJoinBuild", {hashJoin, "CudfHashJoin", "CudfHashJoinBuild"}},
        {"HashJoinProbe", {hashJoin, "CudfHashJoin", "CudfHashJoinProbe"}},
        {"NestedLoopJoinBuild",
         {nestedLoopJoin, "CudfNestedLoopJoin", "CudfNestedLoopJoinBuild"}},
        {"NestedLoopJoinProbe",
         {nestedLoopJoin, "CudfNestedLoopJoin", "CudfNestedLoopJoinProbe"}},
        {"OrderBy",
         {values().orderBy({"c1"}, false).planNode(),
          "CudfOrderBy",
          "CudfOrderBy"}},
        {"TopN",
         {values().topN({"c1"}, 2, false).planNode(), "CudfTopN", "CudfTopN"}},
        {"TopNRowNumber",
         {values().topNRowNumber({"c0"}, {"c1"}, 1, true).planNode(),
          "CudfTopNRowNumber",
          "CudfTopNRowNumber"}},
        {"RowNumber",
         {values().rowNumber({"c0"}).planNode(),
          "CudfRowNumber",
          "CudfRowNumber"}},
        {"TopNRank",
         {values().topNRank("rank", {"c0"}, {"c1"}, 1, true).planNode(),
          "CudfTopNRowNumber",
          "CudfTopNRowNumber"}},
        {"Limit",
         {values().limit(0, 2, false).planNode(), "CudfLimit", "CudfLimit"}},
        {"LocalPartition",
         {localPartition, "CudfLocalPartition", "CudfLocalPartition", 4}},
        {"LocalMerge", {localMerge, "CudfLocalMerge", "CudfLocalMerge", 4}},
        {"AssignUniqueId",
         {values().assignUniqueId().planNode(),
          "CudfAssignUniqueId",
          "CudfAssignUniqueId"}},
        {"MarkDistinct",
         {values().markDistinct("m", {"c0"}).planNode(),
          "CudfMarkDistinct",
          "CudfMarkDistinct"}},
        {"EnforceSingleRow",
         {PlanBuilder().values({single}).enforceSingleRow().planNode(),
          "CudfEnforceSingleRow",
          "CudfEnforceSingleRow"}},
        {"GroupId",
         {values().groupId({"c0"}, {{"c0"}, {}}, {"c1"}).planNode(),
          "CudfGroupId",
          "CudfGroupId"}},
        {"Window",
         {values()
              .window({"row_number() over (partition by c0 order by c1) AS rn"})
              .planNode(),
          "CudfWindow",
          "CudfWindow"}},
    };
  }

  // Plans where the cuDF driver adapter keeps at least one node on the CPU,
  // one for each node definition that has a placement rule, plus unsupported
  // types.
  struct FallbackSample {
    core::PlanNodePtr plan;
    // A CPU operator that both paths must keep.
    std::string cpuOperator;
  };

  std::unordered_map<std::string, FallbackSample> fallbackSamples() {
    auto values = [&] { return PlanBuilder().values({input_}); };
    // date_add with a variable unit has no cuDF implementation.
    auto dates = makeRowVector(
        {"c0", "unit", "d"},
        {makeFlatVector<int64_t>({1, 2, 3}),
         makeFlatVector<std::string>({"day", "week", "month"}),
         makeFlatVector<int32_t>({18'000, 18'100, 18'200}, DATE())});
    const std::string unsupported = "date_add(unit, c0, d)";
    auto build = makeRowVector(
        {"u0", "u1"},
        {makeFlatVector<int64_t>({1, 2, 3}),
         makeFlatVector<int64_t>({5, 25, 7})});
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();

    const auto customType =
        facebook::velox::test::BIGINT_TYPE_WITH_CUSTOM_COMPARISON();
    auto customProbe = makeRowVector(
        {"p_key"}, {makeFlatVector<int64_t>({1, 257, 2}, customType)});
    auto customBuild =
        makeRowVector({"b_key"}, {makeFlatVector<int64_t>({1}, customType)});
    auto zeroColumns = std::make_shared<RowVector>(
        pool(), ROW({}, {}), nullptr, 4, std::vector<VectorPtr>{});
    auto maps = makeRowVector(
        {"c0", "m"},
        {makeFlatVector<int64_t>({3, 1, 2}),
         makeMapVector<int64_t, int64_t>({{{1, 10}}, {{2, 20}}, {{3, 30}}})});
    auto arrays = makeRowVector(
        {"c0", "a"},
        {makeFlatVector<int64_t>({1, 1, 1, 1}),
         makeArrayVector<int64_t>({{2}, {1}, {2}, {3}})});

    // (1, null) is on both sides.
    auto nullableProbe = makeRowVector(
        {"c0", "c1"},
        {makeNullableFlatVector<int64_t>({1, 2}),
         makeNullableFlatVector<int64_t>({std::nullopt, 3})});
    auto nullableBuild = makeRowVector(
        {"u0", "u1"},
        {makeNullableFlatVector<int64_t>({1, 2}),
         makeNullableFlatVector<int64_t>({std::nullopt, 4})});

    return {
        {"NullAsValueJoin",
         {PlanBuilder(ids)
              .values({nullableProbe})
              .hashJoin(
                  {"c0", "c1"},
                  {"u0", "u1"},
                  PlanBuilder(ids).values({nullableBuild}).planNode(),
                  "",
                  {"c0", "c1"},
                  core::JoinType::kAnti,
                  /*nullAware=*/false,
                  /*nullAsValue=*/true)
              .planNode(),
          "HashProbe"}},
        {"NestedLoopJoinCustomComparison",
         {PlanBuilder(ids)
              .values({customProbe})
              .nestedLoopJoin(
                  PlanBuilder(ids).values({customBuild}).planNode(),
                  "p_key = b_key",
                  {"p_key"},
                  core::JoinType::kInner)
              .planNode(),
          "NestedLoopJoinProbe"}},
        {"ZeroColumnFilterProject",
         {PlanBuilder()
              .values({zeroColumns})
              .filter("1 < 2")
              .project({})
              .singleAggregation({}, {"count(1) AS cnt"})
              .planNode(),
          "FilterProject"}},
        {"UnsupportedFilterUnderProject",
         {PlanBuilder()
              .values({dates})
              .filter(unsupported + " > d")
              .project({"c0 + 1 AS x"})
              .planNode(),
          "FilterProject"}},
        {"UnsupportedProjectOverFilter",
         {PlanBuilder()
              .values({dates})
              .filter("c0 > 1")
              .project({unsupported + " AS e"})
              .planNode(),
          "FilterProject"}},
        {"UnsupportedAggregate",
         {values().singleAggregation({"c0"}, {"variance(c1)"}).planNode(),
          "Aggregation"}},
        {"NullAwareAntiJoinWithFilter",
         {values()
              .hashJoin(
                  {"c0"},
                  {"u0"},
                  PlanBuilder(ids).values({build}).planNode(),
                  "c1 > u1",
                  {"c0", "c1"},
                  core::JoinType::kAnti,
                  true)
              .planNode(),
          "HashProbe"}},
        {"UnsupportedJoinFilter",
         {PlanBuilder(ids)
              .values({dates})
              .hashJoin(
                  {"c0"},
                  {"u0"},
                  PlanBuilder(ids).values({build}).planNode(),
                  unsupported + " > d",
                  {"c0", "u1"})
              .planNode(),
          "HashProbe"}},
        {"TopNRankByArray",
         {PlanBuilder()
              .values({arrays})
              .topNRank("rank", {"c0"}, {"a"}, 2, true)
              .planNode(),
          "TopNRowNumber"}},
        {"UnsupportedLocalPartition",
         {values()
              .localPartition(4, {0}, {})
              .singleAggregation({"c0"}, {"sum(c1)"})
              .planNode(),
          "LocalPartition"}},
        {"ScaleWriterLocalPartition",
         {values()
              .project({"c0", "c1"})
              .scaleWriterlocalPartitionRoundRobin()
              .singleAggregation({"c0"}, {"sum(c1)"})
              .planNode(),
          "LocalPartition"}},
        {"MaskedMarkDistinct",
         {values()
              .project({"c0", "c1 > 15 AS mask"})
              .markDistinct({"m0", "m1"}, {"c0"}, {"mask"})
              .planNode(),
          "MarkDistinct"}},
        {"UnsupportedWindowFunction",
         {values()
              .window({"lag(c1, 1 IGNORE NULLS) over "
                       "(partition by c0 order by c1) AS l"})
              .planNode(),
          "Window"}},
        {"UnsupportedType",
         {PlanBuilder().values({maps}).orderBy({"c0"}, false).planNode(),
          "OrderBy"}},
    };
  }

  struct Execution {
    RowVectorPtr results;
    std::unordered_set<std::string> operators;
    // Plan node ID and type of each operator other than the vector
    // conversions, whose IDs differ between the two paths.
    std::set<std::pair<std::string, std::string>> placement;
    int32_t conversions{0};
    // The largest driver count of any operator.
    int32_t numDrivers{0};
  };

  Execution execute(
      const core::PlanNodePtr& plan,
      bool useDriverAdapter,
      int32_t maxDrivers = 1) {
    unregisterCudf();
    CudfConfig::getInstance().driverAdapterEnabled = useDriverAdapter;
    registerCudf();
    std::shared_ptr<::facebook::velox::exec::Task> task;
    auto queryCtx = core::QueryCtx::create(executor_.get());
    auto results =
        AssertQueryBuilder(
            useDriverAdapter ? plan : rewriteToCudfPlan(plan, queryCtx))
            .queryCtx(queryCtx)
            .maxDrivers(maxDrivers)
            .copyResults(pool(), task);
    Execution execution{results};
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        execution.operators.insert(op.operatorType);
        execution.numDrivers = std::max(execution.numDrivers, op.numDrivers);
        if (op.operatorType == "CudfFromVelox" ||
            op.operatorType == "CudfToVelox") {
          ++execution.conversions;
        } else {
          execution.placement.emplace(op.planNodeId, op.operatorType);
        }
      }
    }
    if (useDriverAdapter) {
      // The rewriter cannot be used while the driver adapter is enabled, so
      // put back the setting of the fixture.
      unregisterCudf();
      CudfConfig::getInstance().driverAdapterEnabled = false;
      registerCudf();
    }
    return execution;
  }

  // Runs 'plan' with cuDF unregistered and returns its rows.
  RowVectorPtr executeOnCpu(const core::PlanNodePtr& plan, int32_t maxDrivers) {
    unregisterCudf();
    std::shared_ptr<::facebook::velox::exec::Task> task;
    auto results = AssertQueryBuilder(plan)
                       .queryCtx(core::QueryCtx::create(executor_.get()))
                       .maxDrivers(maxDrivers)
                       .copyResults(pool(), task);
    registerCudf();
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        EXPECT_FALSE(op.operatorType.starts_with("Cudf")) << op.operatorType;
      }
    }
    return results;
  }

  // Checks that the driver adapter run and the rewriter run of 'plan' both
  // returned the rows that the plan returns without cuDF. The two cuDF paths
  // build their operators the same way, so comparing them with each other
  // would miss a mistake they share. 'ordered' also compares the row order.
  void expectCpuResults(
      const core::PlanNodePtr& plan,
      const Execution& legacy,
      const Execution& cudfPlan,
      int32_t maxDrivers = 1,
      bool ordered = false) {
    const auto reference = executeOnCpu(plan, maxDrivers);
    for (const auto& [path, results] :
         {std::pair{"driver adapter", legacy.results},
          std::pair{"rewriter", cudfPlan.results}}) {
      SCOPED_TRACE(path);
      if (ordered) {
        ::facebook::velox::test::assertEqualVectors(reference, results);
      } else {
        EXPECT_TRUE(
            ::facebook::velox::exec::test::assertEqualResults(
                {reference}, {results}));
      }
    }
  }

  RowVectorPtr input_;
  // The session that plans are rewritten for when a test does not run them.
  std::shared_ptr<core::QueryCtx> queryCtx_;

 private:
  bool savedDriverAdapter_;
  bool savedFallback_;
  bool savedConcat_;
};

TEST_F(PlanRewriterTest, adapterCoverage) {
  auto cases = samples();
  // Kept operators have no replacement node: their data boundaries are
  // exercised by scan classification, the merge/partition samples, ordinary
  // Values inputs, and the partitioned-output test below.
  const std::unordered_set<std::string> keptOperators{
      "TableScan",
      "Values",
      "CallbackSink",
      "LocalExchange",
      "PartitionedOutput",
      "UcxExchange",
      "UcxPartitionedOutput"};
  registerAllOperatorAdapters();
  for (const auto& adapter :
       OperatorAdapterRegistry::getInstance().getAdapters()) {
    SCOPED_TRACE(adapter->name());
    if (adapter->keepOperator()) {
      EXPECT_TRUE(keptOperators.contains(adapter->name()))
          << "Add explicit plan-boundary coverage for this kept adapter";
      continue;
    }
    auto it = cases.find(adapter->name());
    ASSERT_NE(it, cases.end()) << "Add a coverage sample for this adapter";
    auto rewritten = rewriteToCudfPlan(it->second.plan, queryCtx_);
    EXPECT_TRUE(containsNode(rewritten, it->second.cudfNode));
  }
}

TEST_F(PlanRewriterTest, loweringSources) {
  std::vector<core::PlanNodePtr> nodes;
  for (const auto& [name, sample] : samples()) {
    nodes.push_back(sample.plan);
  }
  // The samples have neither of these two as their root.
  nodes.push_back(PlanBuilder().values({input_}).filter("c0 > 1").planNode());
  nodes.push_back(
      PlanBuilder().values({input_}).localPartitionRoundRobin().planNode());

  for (const auto& node : nodes) {
    SCOPED_TRACE(node->toString());
    ASSERT_NE(detail::findCudfPlanNodeLowering(node), nullptr);

    // Lowering builds over the sources of the core plan node.
    const auto originalSources = node->sources();
    const auto lowered = detail::tryLower(node, *queryCtx_);
    ASSERT_FALSE(lowered.unsupportedReason.has_value())
        << *lowered.unsupportedReason;
    EXPECT_EQ(lowered.cudfNode->sources(), originalSources);

    // The plan rewriter then gives the cuDF plan node the rewritten sources.
    // These stand in for them.
    std::vector<core::PlanNodePtr> sources;
    for (const auto& source : originalSources) {
      sources.push_back(
          std::make_shared<CudfFromVeloxNode>(source->id() + "_gpu", source));
    }
    const auto rebuilt =
        detail::rebuildCustomCudfPlanNode(lowered.cudfNode, sources);
    EXPECT_EQ(rebuilt->name(), lowered.cudfNode->name());
    EXPECT_TRUE(rebuilt->name().starts_with("Cudf")) << rebuilt->name();
    EXPECT_EQ(rebuilt->id(), node->id());
    EXPECT_EQ(*rebuilt->outputType(), *node->outputType());
    EXPECT_EQ(rebuilt->sources(), sources);
    EXPECT_EQ(lowered.cudfNode->sources(), originalSources);
    EXPECT_EQ(node->sources(), originalSources);
  }

  // A core plan node that cuDF does not run, and a cuDF plan node that has no
  // core plan node.
  const auto values = PlanBuilder().values({input_}).planNode();
  EXPECT_EQ(detail::findCudfPlanNodeLowering(values), nullptr);
  EXPECT_EQ(
      detail::findCudfPlanNodeLowering(
          std::make_shared<CudfFromVeloxNode>("from-velox", values)),
      nullptr);

  // MarkDistinct lowering rejects masks even if called directly.
  const auto maskedMarkDistinct =
      PlanBuilder()
          .values({input_})
          .project({"c0", "c1 > 15 AS mask"})
          .markDistinct({"m0", "m1"}, {"c0"}, {"mask"})
          .planNode();
  const auto* markDistinctLowering =
      detail::findCudfPlanNodeLowering(maskedMarkDistinct);
  ASSERT_NE(markDistinctLowering, nullptr);
  VELOX_ASSERT_THROW(
      markDistinctLowering->lower(maskedMarkDistinct),
      "MarkDistinct masks are not supported by cuDF");

  // So does the lowering of a hash join with nullAsValue.
  const auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  const auto nullAsValueJoin = PlanBuilder(ids)
                                   .values({input_})
                                   .hashJoin(
                                       {"c0"},
                                       {"u0"},
                                       PlanBuilder(ids)
                                           .values({input_})
                                           .project({"c0 AS u0"})
                                           .planNode(),
                                       "",
                                       {"c0"},
                                       core::JoinType::kAnti,
                                       /*nullAware=*/false,
                                       /*nullAsValue=*/true)
                                   .planNode();
  const auto* joinLowering = detail::findCudfPlanNodeLowering(nullAsValueJoin);
  ASSERT_NE(joinLowering, nullptr);
  VELOX_ASSERT_THROW(
      joinLowering->lower(nullAsValueJoin),
      "HashJoin nullAsValue is not supported by cuDF");
}

TEST_F(PlanRewriterTest, batchConcat) {
  // TearDown() restores the setting.
  CudfConfig::getInstance().concatOptimizationEnabled = true;
  const auto cases = samples();

  const auto aggregation =
      rewriteToCudfPlan(cases.at("Aggregation").plan, queryCtx_)->sources()[0];
  ASSERT_TRUE(aggregation->is<CudfAggregationNode>());
  EXPECT_TRUE(aggregation->sources()[0]->is<CudfBatchConcatNode>());

  const auto join = rewriteToCudfPlan(cases.at("HashJoinProbe").plan, queryCtx_)
                        ->sources()[0];
  ASSERT_TRUE(join->is<CudfHashJoinNode>());
  EXPECT_TRUE(join->sources()[0]->is<CudfBatchConcatNode>());
  EXPECT_FALSE(join->sources()[1]->is<CudfBatchConcatNode>());

  const auto limit =
      rewriteToCudfPlan(cases.at("Limit").plan, queryCtx_)->sources()[0];
  ASSERT_TRUE(limit->is<CudfLimitNode>());
  EXPECT_FALSE(limit->sources()[0]->is<CudfBatchConcatNode>());

  // CudfBatchConcatNode has no core plan node, only an operator.
  for (const auto& name : {"Aggregation", "HashJoinProbe"}) {
    SCOPED_TRACE(name);
    const auto& plan = cases.at(name).plan;
    const auto legacy = execute(plan, true);
    const auto rewritten = execute(plan, false);
    EXPECT_TRUE(rewritten.operators.contains("CudfBatchConcat"));
    expectCpuResults(plan, legacy, rewritten);
  }
}

TEST_F(PlanRewriterTest, localPartitionKinds) {
  for (int kind = 0; kind < 4; ++kind) {
    SCOPED_TRACE(kind);
    // Several batches and four drivers, so that the rows go to more than one
    // consumer. The partial and final steps give the same sums however the
    // rows are spread.
    constexpr int32_t kNumDrivers{4};
    auto builder =
        PlanBuilder().values({input_, input_, input_}).project({"c0", "c1"});
    if (kind == 0) {
      builder.localGather();
    } else if (kind == 1) {
      builder.localPartition({"c0"});
    } else if (kind == 2) {
      builder.localPartitionRoundRobin();
    } else {
      builder.localPartitionRoundRobinRow();
    }
    auto plan = builder.partialAggregation({"c0"}, {"sum(c1)"})
                    .localGather()
                    .finalAggregation()
                    .planNode();
    auto cudfPlan = rewriteToCudfPlan(plan, queryCtx_);
    auto finalAggregation = cudfPlan->sources()[0];
    ASSERT_TRUE(finalAggregation->is<CudfAggregationNode>());
    auto gather = finalAggregation->sources()[0];
    ASSERT_TRUE(gather->is<CudfLocalPartitionNode>());
    auto partialAggregation = gather->sources()[0];
    ASSERT_TRUE(partialAggregation->is<CudfAggregationNode>());
    auto partition = partialAggregation->sources()[0];
    ASSERT_TRUE(partition->is<CudfLocalPartitionNode>());
    EXPECT_TRUE(partition->sources()[0]->is<CudfFilterProjectNode>());
    auto legacy = execute(plan, true, kNumDrivers);
    auto rewritten = execute(plan, false, kNumDrivers);
    EXPECT_TRUE(legacy.operators.contains("CudfLocalPartition"));
    EXPECT_TRUE(rewritten.operators.contains("CudfLocalPartition"));
    // Only a gather leaves its consumer with one driver.
    const auto numConsumerDrivers = kind == 0 ? 1 : kNumDrivers;
    EXPECT_EQ(legacy.numDrivers, numConsumerDrivers);
    EXPECT_EQ(rewritten.numDrivers, numConsumerDrivers);
    expectCpuResults(plan, legacy, rewritten, kNumDrivers);
  }
}

TEST_F(PlanRewriterTest, matchesDriverAdapter) {
  // The samples whose plan returns its rows in order.
  const std::unordered_set<std::string> sorted{"OrderBy", "TopN", "LocalMerge"};
  for (const auto& [name, sample] : samples()) {
    SCOPED_TRACE(name);
    auto legacy = execute(sample.plan, true, sample.maxDrivers);
    ASSERT_TRUE(legacy.operators.contains(sample.gpuOperator));
    auto cudfPlan = execute(sample.plan, false, sample.maxDrivers);
    ASSERT_TRUE(cudfPlan.operators.contains(sample.gpuOperator));
    EXPECT_EQ(legacy.numDrivers, sample.maxDrivers);
    EXPECT_EQ(cudfPlan.numDrivers, sample.maxDrivers);
    expectCpuResults(
        sample.plan,
        legacy,
        cudfPlan,
        sample.maxDrivers,
        sorted.contains(name));
  }
}

TEST_F(PlanRewriterTest, cpuFallbackMatchesDriverAdapter) {
  for (const auto& [name, sample] : fallbackSamples()) {
    SCOPED_TRACE(name);
    auto legacy = execute(sample.plan, true);
    auto cudfPlan = execute(sample.plan, false);
    EXPECT_TRUE(legacy.operators.contains(sample.cpuOperator));
    EXPECT_EQ(legacy.placement, cudfPlan.placement);
    EXPECT_EQ(legacy.conversions, cudfPlan.conversions);
    expectCpuResults(sample.plan, legacy, cudfPlan);
  }
}

TEST_F(PlanRewriterTest, decimalCompanionMergeStaysOnCpu) {
  const auto strict = core::QueryCtx::create(
      executor_.get(),
      core::QueryConfig({{CudfConfig::kCudfAllowCpuFallback, "false"}}));
  const auto values = makeRowVector(
      {"k", "v"},
      {makeFlatVector<int64_t>({1, 1, 2}),
       makeFlatVector<int64_t>({100, 250, 500}, DECIMAL(12, 2))});
  for (const std::string function : {"avg", "sum"}) {
    SCOPED_TRACE(function);
    // Use real CPU states, not a hand-crafted binary encoding.
    const auto partial =
        PlanBuilder()
            .values({values})
            .singleAggregation({"k"}, {function + "_partial(v)"})
            .planNode();
    const auto states = executeOnCpu(partial, 1);
    ASSERT_TRUE(states->type()->childAt(1)->isVarbinary());
    for (const auto& keys : std::vector<std::vector<std::string>>{{"k"}, {}}) {
      SCOPED_TRACE(keys.size());
      const auto plan = PlanBuilder()
                            .values({states, states})
                            .singleAggregation(keys, {function + "_merge(a0)"})
                            .planNode();
      const auto root = rewriteToCudfPlan(plan, queryCtx_);
      ASSERT_TRUE(root->is<core::AggregationNode>());
      VELOX_ASSERT_USER_THROW(
          rewriteToCudfPlan(plan, strict), "CPU fallback is disabled");
      const auto legacy = execute(plan, true);
      const auto rewritten = execute(plan, false);
      EXPECT_TRUE(legacy.operators.contains("Aggregation"));
      EXPECT_EQ(legacy.placement, rewritten.placement);
      expectCpuResults(plan, legacy, rewritten);
    }
  }
}

class HostOnlyFilterNode final : public core::FilterNode {
 public:
  using core::FilterNode::FilterNode;

  std::string_view name() const override {
    return "HostOnlyFilter";
  }
};

class HostFilterDescriptor final : public CudfPlanNodeDescriptor {
 public:
  bool canHandle(const core::PlanNode& node) const override {
    return typeid(node) == typeid(HostOnlyFilterNode);
  }

  CudfPlanNodeTraits traits(const core::PlanNode&, const core::QueryCtx&)
      const override {
    return {{VectorRepresentation::kVelox}, VectorRepresentation::kVelox};
  }

  core::PlanNodePtr withSources(
      const core::PlanNodePtr& node,
      std::vector<core::PlanNodePtr> sources) const override {
    VELOX_CHECK_EQ(sources.size(), 1);
    return std::make_shared<HostOnlyFilterNode>(
        node->id(), node->as<core::FilterNode>()->filter(), sources[0]);
  }
};
TEST_F(PlanRewriterTest, customFilterContract) {
  registerCudfPlanNodeDescriptor(
      "host-filter-test", std::make_shared<HostFilterDescriptor>());
  SCOPE_EXIT {
    unregisterCudfPlanNodeDescriptor("host-filter-test");
  };

  for (bool gpuSource : {false, true}) {
    SCOPED_TRACE(gpuSource);
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    auto builder = PlanBuilder(ids).values({input_});
    if (gpuSource) {
      builder.project({"c0", "c1 + 1 AS c1"});
    }
    auto filter = builder.filter("c0 > 1").planNode();
    auto custom = std::make_shared<HostOnlyFilterNode>(
        filter->id(),
        filter->as<core::FilterNode>()->filter(),
        filter->sources()[0]);
    auto plan =
        PlanBuilder(custom, ids).project({"c0", "c1 + 1 AS x"}).planNode();
    auto queryCtx = core::QueryCtx::create(executor_.get());
    auto cudfPlan = rewriteToCudfPlan(plan, queryCtx);
    ASSERT_TRUE(cudfPlan->is<core::ProjectNode>());
    auto retained = cudfPlan->sources()[0];
    ASSERT_TRUE(retained->is<HostOnlyFilterNode>());
    EXPECT_EQ(retained->id(), custom->id());
    if (gpuSource) {
      ASSERT_TRUE(retained->sources()[0]->is<CudfToVeloxNode>());
      EXPECT_TRUE(
          retained->sources()[0]->sources()[0]->is<CudfFilterProjectNode>());
    } else {
      EXPECT_EQ(retained, custom);
    }

    auto task =
        AssertQueryBuilder(cudfPlan)
            .queryCtx(queryCtx)
            .maxDrivers(1)
            .assertResults(makeRowVector(
                {"c0", "x"},
                {makeFlatVector<int64_t>({2, 3}),
                 makeFlatVector<int64_t>({21 + gpuSource, 41 + gpuSource})}));
    bool foundCpuFilterProject{false};
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        if (op.planNodeId == plan->id()) {
          EXPECT_EQ(op.operatorType, "FilterProject");
          foundCpuFilterProject = true;
        }
      }
    }
    EXPECT_TRUE(foundCpuFilterProject);

    // With CPU fallback disabled the Project runs on the GPU by itself, above
    // the Filter of the application.
    auto strictQueryCtx = core::QueryCtx::create(
        executor_.get(),
        core::QueryConfig({{CudfConfig::kCudfAllowCpuFallback, "false"}}));
    auto strict = rewriteToCudfPlan(plan, strictQueryCtx);
    ASSERT_TRUE(strict->is<CudfToVeloxNode>());
    auto gpuProject = strict->sources()[0];
    ASSERT_TRUE(gpuProject->is<CudfFilterProjectNode>());
    EXPECT_EQ(gpuProject->id(), plan->id());
    ASSERT_TRUE(gpuProject->sources()[0]->is<CudfFromVeloxNode>());
    auto strictFilter = gpuProject->sources()[0]->sources()[0];
    ASSERT_TRUE(strictFilter->is<HostOnlyFilterNode>());
    EXPECT_EQ(strictFilter->id(), custom->id());
    AssertQueryBuilder(strict)
        .queryCtx(strictQueryCtx)
        .maxDrivers(1)
        .assertResults(makeRowVector(
            {"c0", "x"},
            {makeFlatVector<int64_t>({2, 3}),
             makeFlatVector<int64_t>({21 + gpuSource, 41 + gpuSource})}));
  }
}

// A subclass of a core plan node may add behaviour, so it does not run as the
// cuDF plan node of its base class.
TEST_F(PlanRewriterTest, coreSubclass) {
  class CustomLimitNode final : public core::LimitNode {
   public:
    using core::LimitNode::LimitNode;
  };
  class CustomFilterNode final : public core::FilterNode {
   public:
    using core::FilterNode::FilterNode;
  };
  class CustomLocalMergeNode final : public core::LocalMergeNode {
   public:
    using core::LocalMergeNode::LocalMergeNode;
  };
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto values = PlanBuilder(ids).values({input_}).planNode();

  auto limit = std::make_shared<CustomLimitNode>("limit", 0, 2, false, values);
  EXPECT_EQ(rewriteToCudfPlan(limit, queryCtx_), limit);

  // The driver adapter leaves its operator on the CPU too.
  {
    auto adapted = execute(limit, /*useDriverAdapter=*/true);
    EXPECT_TRUE(adapted.operators.contains("Limit"));
    EXPECT_FALSE(adapted.operators.contains("CudfLimit"));
    EXPECT_EQ(adapted.results->size(), 2);
  }

  // A local merge is two operators: the CallbackSink that ends the pipeline
  // of each source, and the LocalMerge. The driver adapter leaves both on the
  // CPU, so the CudfOrderBy below hands Velox vectors to the sink.
  {
    auto merge = PlanBuilder()
                     .values({input_})
                     .orderBy({"c1 DESC"}, true)
                     .localMerge({"c1 DESC"})
                     .planNode();
    const auto* coreMerge = merge->as<core::LocalMergeNode>();
    auto customMerge = std::make_shared<CustomLocalMergeNode>(
        "merge",
        coreMerge->sortingKeys(),
        coreMerge->sortingOrders(),
        merge->sources());
    auto adapted = execute(customMerge, /*useDriverAdapter=*/true);
    EXPECT_TRUE(adapted.operators.contains("CudfOrderBy"));
    EXPECT_TRUE(adapted.operators.contains("LocalMerge"));
    EXPECT_FALSE(adapted.operators.contains("CudfLocalMerge"));
    ::facebook::velox::test::assertEqualVectors(
        makeRowVector(
            {"c0", "c1"},
            {makeFlatVector<int64_t>({3, 1, 2, 1}),
             makeFlatVector<int64_t>({40, 30, 20, 10})}),
        adapted.results);
  }

  // The Project still runs on the GPU, but not fused with the Filter.
  auto filter = PlanBuilder().values({input_}).filter("c0 > 1").planNode();
  core::PlanNodePtr customFilter = std::make_shared<CustomFilterNode>(
      "filter", filter->as<core::FilterNode>()->filter(), values);
  auto plan =
      PlanBuilder(customFilter, ids).project({"c0 + 1 AS x"}).planNode();
  auto cudfPlan = rewriteToCudfPlan(plan, queryCtx_);
  ASSERT_TRUE(cudfPlan->is<CudfToVeloxNode>());
  auto project = cudfPlan->sources()[0]->as<CudfFilterProjectNode>();
  ASSERT_NE(project, nullptr);
  ASSERT_TRUE(project->sources()[0]->is<CudfFromVeloxNode>());
  EXPECT_EQ(project->sources()[0]->sources()[0], customFilter);

  // The driver adapter does not fuse the custom Filter into a cuDF operator.
  {
    auto adapted = execute(plan, /*useDriverAdapter=*/true);
    EXPECT_TRUE(adapted.operators.contains("FilterProject"));
    EXPECT_FALSE(adapted.operators.contains("CudfFilterProject"));
  }
}

// A key of a type with custom comparison keeps the node on the CPU: cuDF
// would hash, compare or sort its cudfPlan value. Only the columns that a key
// reads count, and each row here also has a custom comparison column that no
// key reads.
TEST_F(PlanRewriterTest, customComparisonKeys) {
  const auto customType =
      ::facebook::velox::test::BIGINT_TYPE_WITH_CUSTOM_COMPARISON();
  // Returns plans that each have 'keyType' in exactly one list of keys and
  // BIGINT elsewhere.
  const auto makePlans = [&](const TypePtr& keyType) {
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    const auto source = [&](const std::string& prefix) {
      return PlanBuilder(ids).values({BaseVector::create<RowVector>(
          ROW(
              {{prefix + "k", keyType},
               {prefix + "v", BIGINT()},
               {prefix + "p", customType}}),
          0,
          pool())});
    };
    const auto build = source("u_").planNode();
    return std::vector<core::PlanNodePtr>{
        source("").singleAggregation({"k"}, {}).planNode(),
        source("").hashJoin({"k"}, {"u_k"}, build, "", {"v"}).planNode(),
        source("").hashJoin({"v"}, {"u_v"}, build, "k = u_k", {"v"}).planNode(),
        source("").nestedLoopJoin(build, "k = u_k", {"v"}).planNode(),
        source("").orderBy({"k"}, false).planNode(),
        source("").topN({"k"}, 1, false).planNode(),
        source("").rowNumber({"k"}).planNode(),
        source("").topNRowNumber({"k"}, {"v"}, 1, true).planNode(),
        source("").topNRowNumber({"v"}, {"k"}, 1, true).planNode(),
        source("").markDistinct("m", {"k"}).planNode(),
        source("").localMerge({"k"}).planNode(),
        source("")
            .window({"count(v) over (partition by k order by v)"})
            .planNode(),
        source("")
            .window({"count(v) over (partition by v order by k)"})
            .planNode(),
    };
  };

  for (const auto& keyType :
       std::vector<TypePtr>{customType, ROW({customType})}) {
    for (const auto& plan : makePlans(keyType)) {
      SCOPED_TRACE(plan->toString(true, false));
      const auto reason = detail::tryLower(plan, *queryCtx_).unsupportedReason;
      ASSERT_TRUE(reason.has_value());
      EXPECT_THAT(*reason, testing::HasSubstr("custom comparison"));
    }
  }
  for (const auto& plan : makePlans(BIGINT())) {
    SCOPED_TRACE(plan->toString(true, false));
    const auto lowered = detail::tryLower(plan, *queryCtx_);
    EXPECT_EQ(lowered.unsupportedReason, std::nullopt);
  }

  // A join condition is folded first. This one has a TIMESTAMP WITH TIME ZONE
  // only inside an expression that folds to a constant, so nothing with
  // custom comparison is left.
  {
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    const auto source = [&](const std::string& name) {
      return PlanBuilder(ids).values(
          {BaseVector::create<RowVector>(ROW(name, BIGINT()), 0, pool())});
    };
    const auto plan = source("k")
                          .nestedLoopJoin(
                              source("u_k").planNode(),
                              "k > year(from_unixtime(0.0, 'UTC'))",
                              {"k"})
                          .planNode();
    EXPECT_EQ(
        detail::tryLower(plan, *queryCtx_).unsupportedReason, std::nullopt);
  }
}

// The cuDF nested loop join fills only probe columns and the match column of
// a left semi project join, and core accepts build columns in that output.
TEST_F(PlanRewriterTest, semiProjectBuildColumn) {
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  const auto source = [&](const std::string& name) {
    return PlanBuilder(ids)
        .values({BaseVector::create<RowVector>(ROW(name, BIGINT()), 0, pool())})
        .planNode();
  };
  const auto makePlan = [&](const RowTypePtr& outputType) {
    return std::make_shared<core::NestedLoopJoinNode>(
        ids->next(),
        core::JoinType::kLeftSemiProject,
        nullptr,
        source("k"),
        source("u_k"),
        outputType);
  };

  EXPECT_EQ(
      detail::tryLower(
          makePlan(ROW({{"k", BIGINT()}, {"u_k", BIGINT()}, {"m", BOOLEAN()}})),
          *queryCtx_)
          .unsupportedReason,
      "NestedLoopJoin left semi project join cannot output build columns: u_k");
  EXPECT_EQ(
      detail::tryLower(
          makePlan(ROW({{"k", BIGINT()}, {"m", BOOLEAN()}})), *queryCtx_)
          .unsupportedReason,
      std::nullopt);
}

// The constructor of a cuDF plan node throws for arguments that no operator
// can run. Such a plan is invalid, which is different from a plan that cuDF
// does not support, so the rewrite fails and does not leave the node on the
// CPU. core::LocalMergeNode does not check its sorting orders, and LocalMerge
// reads one for each sorting key.
TEST_F(PlanRewriterTest, localMergeSortingOrders) {
  auto field = [](const std::string& name) {
    return std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), name);
  };
  auto merge = std::make_shared<core::LocalMergeNode>(
      "merge",
      std::vector<core::FieldAccessTypedExprPtr>{field("c0"), field("c1")},
      std::vector<core::SortOrder>{core::kAscNullsLast},
      std::vector<core::PlanNodePtr>{
          PlanBuilder().values({input_}).planNode()});
  VELOX_ASSERT_USER_THROW(
      rewriteToCudfPlan(merge, queryCtx_),
      "Number of sorting keys and sorting orders in CudfLocalMerge must be the same");
}

// FilterProject does not run a lazy dereference over a filter on the CPU
// either, so the rewrite fails for the pair.
TEST_F(PlanRewriterTest, lazyDereferenceOverFilter) {
  auto filter = PlanBuilder().values({input_}).filter("c0 > 1").planNode();
  auto lazy = std::make_shared<core::LazyDereferenceNode>(
      "lazy",
      std::vector<std::string>{"c0"},
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0")},
      filter);
  VELOX_ASSERT_USER_THROW(
      rewriteToCudfPlan(lazy, queryCtx_),
      "CudfFilterProject lazy dereference must not have a filter");
}

// A fixed point runs its nested plans as subtasks, and the rewriter does not
// rewrite them, so it fails a plan that has one anywhere.
TEST_F(PlanRewriterTest, fixedPoint) {
  const auto schema = ROW("x", BIGINT());
  const auto fixedPoint = std::make_shared<core::FixedPointNode>(
      "fixed_point",
      std::vector<core::StateDeclarationPtr>{
          std::make_shared<core::VectorStateDeclaration>(
              "n", schema, /*initialPlan=*/nullptr, /*append=*/false)},
      std::vector<core::PlanNodePtr>{std::make_shared<core::StateSourceNode>(
          "state_source", "n", schema->names(), /*delta=*/false, schema)},
      core::ConvergenceConfig{
          .maxIterations = 1, .errorWhenMaxIterationReached = false},
      "n");
  // TearDown() restores the setting.
  for (const bool allowCpuFallback : {true, false}) {
    SCOPED_TRACE(allowCpuFallback);
    CudfConfig::getInstance().allowCpuFallback = allowCpuFallback;
    VELOX_ASSERT_USER_THROW(
        rewriteToCudfPlan(fixedPoint, queryCtx_),
        "FixedPoint is not supported by the cuDF plan rewriter: fixed_point");
    VELOX_ASSERT_USER_THROW(
        rewriteToCudfPlan(
            PlanBuilder()
                .addNode([&](auto, auto) { return fixedPoint; })
                .project({"x + 1"})
                .planNode(),
            queryCtx_),
        "FixedPoint is not supported by the cuDF plan rewriter: fixed_point");
  }
}

TEST_F(PlanRewriterTest, cpuNodesRebuilt) {
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto gpuRegion = [&] {
    return PlanBuilder(ids).values({input_}).project({"c0", "c1 + 1 AS c1"});
  };
  auto build = makeRowVector(
      {"u0", "u1"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({5, 50})});
  // These run on the CPU, so the driver adapter path is the reference.
  const std::vector<core::PlanNodePtr> executable{
      gpuRegion()
          .parallelProject({{"c0 * 2 AS a"}, {"c1 * 2 AS b"}})
          .planNode(),
      gpuRegion().enforceDistinct({"c0", "c1"}, "Duplicate row").planNode(),
      gpuRegion()
          .markSorted("sorted", {"c1"}, {core::kAscNullsLast})
          .planNode(),
      core::MixedUnionNode::Builder()
          .id("union")
          .sources({gpuRegion().planNode(), gpuRegion().planNode()})
          .build(),
      gpuRegion()
          .hashJoin(
              {"c0"},
              {"u0"},
              PlanBuilder(ids)
                  .values({build})
                  .project({"u0", "u1 + 1 AS u1"})
                  .planNode(),
              "c1 > u1",
              {"c0", "c1"},
              core::JoinType::kAnti,
              true)
          .planNode(),
  };
  // These need an RPC service, a Python environment, vector index format, or
  // fixed-point state to run.
  auto queries = makeRowVector(
      {"t0", "t1"},
      {makeFlatVector<int64_t>({1}), makeArrayVector<float>({{1.0f, 0.0f}})});
  auto indexes = makeRowVector(
      {"u0", "u1"},
      {makeFlatVector<int64_t>({1}),
       makeFlatVector<std::string>({"index"}, VARBINARY())});
  const auto rpcPlan = std::make_shared<core::RPCNode>(
      "rpc",
      gpuRegion().planNode(),
      std::make_shared<core::CallTypedExpr>(
          BIGINT(),
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0")},
          "test_rpc"),
      "r",
      ROW({"c0", "c1", "r"}, BIGINT()),
      rpc::RPCStreamingMode::kBatch,
      /*dispatchBatchSize=*/16,
      /*executionPhase=*/"SUBMIT");
  const auto vectorSearchPlan =
      PlanBuilder(ids)
          .values({queries})
          .limit(0, 10, false)
          .vectorSearchJoin(
              {"t0"},
              {"u0"},
              PlanBuilder(ids).values({indexes}).limit(0, 10, false).planNode(),
              "t1",
              "u1",
              /*k=*/5,
              {"t0", "id", "score"},
              "id",
              "score",
              core::JoinType::kLeft,
              {{"ivf.nprobe", "4"}})
          .planNode();
  const auto pythonCallPlan = std::make_shared<core::PythonCallNode>(
      "python_call",
      "file:///usr/bin/python3",
      "3.12",
      folly::F14FastMap<std::string, core::PythonCallNode::Function>{
          {"double_it", {"double_it", "double_it code"}}},
      std::vector<std::string>{"r"},
      std::vector<core::CallTypedExprPtr>{std::make_shared<core::CallTypedExpr>(
          BIGINT(),
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0")},
          "double_it")},
      ROW({"c0", "c1", "r"}, BIGINT()),
      gpuRegion().planNode());
  const std::vector<core::PlanNodePtr> planOnly{
      rpcPlan,
      pythonCallPlan,
      vectorSearchPlan,
      std::make_shared<core::StateHashJoinNode>(
          "state_join",
          "state",
          std::vector<std::string>{"c0"},
          input_->rowType(),
          gpuRegion().planNode()),
  };

  auto checkRewrite = [&](const core::PlanNodePtr& plan) {
    SCOPED_TRACE(plan->name());
    auto cudfPlan = rewriteToCudfPlan(plan, queryCtx_);
    EXPECT_EQ(cudfPlan->id(), plan->id());
    EXPECT_TRUE(typeid(*cudfPlan) == typeid(*plan));
    for (const auto& source : cudfPlan->sources()) {
      EXPECT_TRUE(source->is<CudfToVeloxNode>());
    }
    return cudfPlan;
  };
  for (const auto& plan : executable) {
    checkRewrite(plan);
    auto legacy = execute(plan, true);
    auto cudfPlan = execute(plan, false);
    EXPECT_EQ(legacy.placement, cudfPlan.placement);
    expectCpuResults(plan, legacy, cudfPlan);
  }
  for (const auto& plan : planOnly) {
    auto cudfPlan = checkRewrite(plan);
    if (const auto* rpc = dynamic_cast<const core::RPCNode*>(cudfPlan.get())) {
      EXPECT_EQ(rpc->executionPhase(), "SUBMIT");
    }
    if (const auto* pythonCall =
            dynamic_cast<const core::PythonCallNode*>(cudfPlan.get())) {
      EXPECT_EQ(pythonCall->environmentUri(), pythonCallPlan->environmentUri());
      EXPECT_EQ(pythonCall->pythonVersion(), pythonCallPlan->pythonVersion());
      EXPECT_TRUE(pythonCall->functions() == pythonCallPlan->functions());
      EXPECT_EQ(pythonCall->names(), pythonCallPlan->names());
      EXPECT_EQ(pythonCall->calls(), pythonCallPlan->calls());
    }
  }

  // LazyDereferenceNode derives from ProjectNode without its own accept()
  // overload; verify it is rebuilt as LazyDereferenceNode when kept on CPU.
  {
    const auto fieldType = ROW("a", BIGINT());
    const auto structType = ROW("s", fieldType);
    auto ucxMerge = std::make_shared<core::MergeExchangeNode>(
        "ucx_merge",
        structType,
        std::vector<core::FieldAccessTypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(fieldType, "s")},
        std::vector<core::SortOrder>{core::kAscNullsLast},
        core::ShuffleOptions{
            .transportKind = std::string{core::TransportKind::kUcx}});
    auto lazy = std::make_shared<core::LazyDereferenceNode>(
        "lazy",
        std::vector<std::string>{"s"},
        std::vector<core::TypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(fieldType, "s")},
        ucxMerge);
    auto cpuQueryCtx = core::QueryCtx::create(
        executor_.get(),
        core::QueryConfig({{CudfConfig::kCudfEnabled, "false"}}));
    auto cudfPlan = rewriteToCudfPlan(lazy, cpuQueryCtx);
    EXPECT_TRUE(typeid(*cudfPlan) == typeid(core::LazyDereferenceNode));
    ASSERT_EQ(cudfPlan->sources().size(), 1);
    EXPECT_TRUE(cudfPlan->sources()[0]->is<CudfToVeloxNode>());
  }

  // An unregistered subclass of a core node is rejected rather than sliced to
  // its base class.
  {
    class UnregisteredRowNumberNode final : public core::RowNumberNode {
     public:
      using core::RowNumberNode::RowNumberNode;
    };
    auto custom = std::make_shared<UnregisteredRowNumberNode>(
        "custom_rn",
        std::vector<core::FieldAccessTypedExprPtr>{},
        std::nullopt,
        /*generateRowNumber=*/true,
        gpuRegion().planNode());
    VELOX_ASSERT_THROW(
        rewriteToCudfPlan(custom, queryCtx_),
        "A plan node without rebuilding support must register a CudfPlanNodeDescriptor: RowNumber (custom_rn)");
  }
}

TEST_F(PlanRewriterTest, aggregationVariants) {
  for (const auto& sample : std::vector<Sample>{
           {PlanBuilder()
                .values({input_})
                .singleAggregation({}, {"sum(c1)"})
                .planNode(),
            "CudfAggregation",
            "CudfReduceSINGLE"},
           {PlanBuilder()
                .values({input_})
                .singleAggregation({"c0"}, {})
                .planNode(),
            "CudfAggregation",
            "CudfDistinctSINGLE"}}) {
    SCOPED_TRACE(sample.gpuOperator);
    auto legacy = execute(sample.plan, true);
    auto cudfPlan = execute(sample.plan, false);
    ASSERT_TRUE(legacy.operators.contains(sample.gpuOperator));
    ASSERT_TRUE(cudfPlan.operators.contains(sample.gpuOperator));
    expectCpuResults(sample.plan, legacy, cudfPlan);
  }
}

TEST_F(PlanRewriterTest, partitionedOutput) {
  auto plan = PlanBuilder()
                  .values({input_})
                  .project({"c0", "c1 + 1 AS x"})
                  .partitionedOutput({}, 1)
                  .planNode();
  auto rewritten = rewriteToCudfPlan(plan, queryCtx_);
  ASSERT_TRUE(rewritten->is<core::PartitionedOutputNode>());
  ASSERT_TRUE(rewritten->sources()[0]->is<CudfToVeloxNode>());
  EXPECT_TRUE(containsNode(rewritten, "CudfFilterProject"));
}

TEST_F(PlanRewriterTest, cpuFallbackRegions) {
  auto arrays = makeRowVector(
      {"c0", "a"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeArrayVector<int64_t>({{10, 20}, {}, {30}})});
  auto unnest = PlanBuilder()
                    .values({arrays})
                    .project({"c0", "a"})
                    .unnest({"c0"}, {"a"})
                    .project({"c0", "a_e + 1 AS x"})
                    .planNode();
  auto expand = PlanBuilder()
                    .values({input_})
                    .project({"c0", "c1 + 1 AS c1"})
                    .expand({{"c0", "c1", "0 AS gid"}, {"c0", "NULL", "1"}})
                    .project({"c0", "c1", "gid"})
                    .planNode();
  for (const auto& plan : {unnest, expand}) {
    auto cudfPlan = rewriteToCudfPlan(plan, queryCtx_);
    ASSERT_TRUE(cudfPlan->is<CudfToVeloxNode>());
    auto project = cudfPlan->sources()[0];
    ASSERT_TRUE(project->is<CudfFilterProjectNode>());
    auto upload = project->sources()[0];
    ASSERT_TRUE(upload->is<CudfFromVeloxNode>());
    auto cpuNode = upload->sources()[0];
    ASSERT_TRUE(
        cpuNode->is<core::UnnestNode>() || cpuNode->is<core::ExpandNode>());
    ASSERT_TRUE(cpuNode->sources()[0]->is<CudfToVeloxNode>());
    ASSERT_TRUE(
        cpuNode->sources()[0]->sources()[0]->is<CudfFilterProjectNode>());
    auto legacy = execute(plan, true);
    auto rewritten = execute(plan, false);
    expectCpuResults(plan, legacy, rewritten);
  }
}

TEST_F(PlanRewriterTest, gpuConnectors) {
  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  const std::string hiveId = "plan-rewriter-hive";
  const std::string icebergId = "plan-rewriter-iceberg";
  auto& registry = ::facebook::velox::connector::ConnectorRegistry::global();
  registry.insert(
      hiveId,
      std::make_shared<connector::hive::CudfHiveConnector>(
          hiveId, properties, executor_.get()));
  registry.insert(
      icebergId,
      std::make_shared<connector::hive::iceberg::CudfIcebergConnector>(
          icebergId, properties, executor_.get()));
  SCOPE_EXIT {
    registry.erase(hiveId);
    registry.erase(icebergId);
  };
  for (const auto& id : {hiveId, icebergId}) {
    SCOPED_TRACE(id);
    auto plan = PlanBuilder()
                    .startTableScan()
                    .connectorId(id)
                    .outputType(input_->rowType())
                    .endTableScan()
                    .planNode();
    auto rewritten = rewriteToCudfPlan(plan, queryCtx_);
    ASSERT_TRUE(rewritten->is<CudfToVeloxNode>());
    EXPECT_EQ(rewritten->sources()[0], plan);
  }
}

} // namespace
} // namespace facebook::velox::cudf_velox::test
