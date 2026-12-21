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
#include "velox/experimental/cudf/exec/CudfPlanRewriter.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/FixedPointPlanNodes.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/RoundRobinPartitionFunction.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/type/tests/utils/CustomTypesForTesting.h"
#include "velox/vector/arrow/Abi.h"

#include <gmock/gmock.h>

#include <atomic>
#include <future>

namespace facebook::velox::cudf_velox::test {
namespace {
using exec::test::AssertQueryBuilder;
using exec::test::PlanBuilder;
using Kind = VectorRepresentation;

// Represents an application-owned node, with no cuDF base class.
class AppNode : public core::PlanNode {
 public:
  AppNode(
      core::PlanNodeId id,
      std::vector<core::PlanNodePtr> sources,
      RowTypePtr outputType,
      CudfPlanNodeTraits traits)
      : PlanNode(std::move(id)),
        sources_(std::move(sources)),
        outputType_(std::move(outputType)),
        traits_(std::move(traits)) {}
  const RowTypePtr& outputType() const override {
    return outputType_;
  }
  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }
  std::string_view name() const override {
    return "AppForward";
  }
  const CudfPlanNodeTraits& traits() const {
    return traits_;
  }

 private:
  void addDetails(std::stringstream&) const override {}
  const std::vector<core::PlanNodePtr> sources_;
  const RowTypePtr outputType_;
  const CudfPlanNodeTraits traits_;
};

// Represents an application-owned subclass of a core exchange that reads a
// source, which a core exchange does not have.
class ExchangeWithSourceNode : public core::ExchangeNode {
 public:
  ExchangeWithSourceNode(
      const core::PlanNodeId& id,
      core::ShuffleOptions shuffleOptions,
      core::PlanNodePtr source)
      : ExchangeNode(id, source->outputType(), std::move(shuffleOptions)),
        sources_{std::move(source)} {}
  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

 private:
  const std::vector<core::PlanNodePtr> sources_;
};

// Represents a partition function that cuDF does not implement.
class AppPartitionFunctionSpec : public core::PartitionFunctionSpec {
 public:
  std::unique_ptr<core::PartitionFunction> create(
      int /*numPartitions*/,
      bool /*localExchange*/) const override {
    VELOX_UNREACHABLE();
  }
  std::string toString() const override {
    return "APP";
  }
  folly::dynamic serialize() const override {
    VELOX_UNREACHABLE();
  }
};

class AppDescriptor : public CudfPlanNodeDescriptor {
 public:
  explicit AppDescriptor(
      bool staleSources = false,
      bool changeSchema = false,
      bool changeId = false)
      : staleSources_(staleSources),
        changeSchema_(changeSchema),
        changeId_(changeId) {}
  bool canHandle(const core::PlanNode& node) const override {
    return typeid(node) == typeid(AppNode);
  }
  CudfPlanNodeTraits traits(const core::PlanNode& node, const core::QueryCtx&)
      const override {
    return static_cast<const AppNode&>(node).traits();
  }
  core::PlanNodePtr withSources(
      const core::PlanNodePtr& node,
      std::vector<core::PlanNodePtr> sources) const override {
    if (staleSources_) {
      return node;
    }
    return std::make_shared<AppNode>(
        changeId_ ? node->id() + "-changed" : node->id(),
        std::move(sources),
        changeSchema_ ? ROW("changed", BIGINT()) : node->outputType(),
        static_cast<const AppNode&>(*node).traits());
  }

 private:
  const bool staleSources_;
  const bool changeSchema_;
  const bool changeId_;
};

class NativeGpuNode : public CudfUnaryPlanNode {
 public:
  NativeGpuNode(core::PlanNodeId id, core::PlanNodePtr source)
      : CudfUnaryPlanNode(id, source, source->outputType()) {}
  std::string_view name() const override {
    return "NativeGpuForward";
  }
  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<NativeGpuNode>(std::move(sources));
  }

 private:
  void addDetails(std::stringstream&) const override {}
};

class ForwardOperator : public exec::Operator {
 public:
  ForwardOperator(
      int32_t id,
      exec::DriverCtx* ctx,
      const core::PlanNodePtr& node,
      Kind input)
      : Operator(ctx, node->outputType(), id, node->id(), "AppForward"),
        expectedInput_(input) {}
  bool needsInput() const override {
    return !done_ && !pending_;
  }
  void addInput(RowVectorPtr input) override {
    const bool device = dynamic_cast<CudfVector*>(input.get()) != nullptr;
    VELOX_CHECK_EQ(expectedInput_ == Kind::kCudf, device);
    pending_ = std::move(input);
  }
  RowVectorPtr getOutput() override {
    return std::exchange(pending_, nullptr);
  }
  void noMoreInput() override {
    Operator::noMoreInput();
    done_ = true;
  }
  bool isFinished() override {
    return done_ && !pending_;
  }
  exec::BlockingReason isBlocked(ContinueFuture*) override {
    return exec::BlockingReason::kNotBlocked;
  }
  void close() override {
    pending_.reset();
    Operator::close();
  }

 private:
  const Kind expectedInput_;
  RowVectorPtr pending_;
  bool done_{false};
};

class AppTranslator : public exec::Operator::PlanNodeTranslator {
 public:
  std::unique_ptr<exec::Operator> toOperator(
      exec::DriverCtx* ctx,
      int32_t id,
      const core::PlanNodePtr& node) override {
    if (auto* app = dynamic_cast<const AppNode*>(node.get())) {
      return std::make_unique<ForwardOperator>(
          id, ctx, node, app->traits().inputs.at(0));
    }
    if (dynamic_cast<const NativeGpuNode*>(node.get())) {
      return std::make_unique<ForwardOperator>(id, ctx, node, Kind::kCudf);
    }
    return nullptr;
  }
};

class PhysicalPlanTest : public exec::test::OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    auto& config = CudfConfig::getInstance();
    saved_.emplace(config);
    config.enabled = true;
    config.driverAdapterEnabled = false;
    config.allowCpuFallback = true;
    config.concatOptimizationEnabled = false;
    registerCudf();
    registerCudfPlanNodeDescriptor(
        "app-test", std::make_shared<AppDescriptor>());
    exec::Operator::registerOperator(std::make_unique<AppTranslator>());
    queryCtx_ = core::QueryCtx::create(executor_.get());
    input_ = makeRowVector({"k"}, {makeFlatVector<int64_t>({3, 1, 2})});
  }
  void TearDown() override {
    unregisterCudfPlanNodeDescriptor("app-test");
    input_.reset();
    queryCtx_.reset();
    unregisterCudf();
    CudfConfig::getInstance() = *saved_;
    OperatorTestBase::TearDown();
  }
  core::PlanNodePtr rewrite(
      const core::PlanNodePtr& plan,
      Kind output = Kind::kVelox,
      bool allowCpuFallback = true) {
    CudfPlanRewriter::Config config;
    config.queryCtx = queryCtx_;
    config.taskOutput = output;
    config.allowCpuFallback = allowCpuFallback;
    return CudfPlanRewriter::rewrite(plan, config);
  }
  core::PlanNodePtr values() {
    return PlanBuilder().values({input_}).planNode();
  }
  using Keys = std::vector<core::FieldAccessTypedExprPtr>;
  using Orders = std::vector<core::SortOrder>;
  // Returns the device source that the constructor tests build nodes over.
  core::PlanNodePtr upload() {
    return std::make_shared<CudfFromVeloxNode>("upload", values());
  }
  // Returns the build side of the joins in the constructor tests. A join
  // takes no output column that is in both of its sources.
  core::PlanNodePtr buildUpload() {
    return std::make_shared<CudfFromVeloxNode>(
        "build-upload",
        PlanBuilder()
            .values({makeRowVector({"u"}, {makeFlatVector<int64_t>({1})})})
            .planNode());
  }
  // Returns a reference to a BIGINT column.
  static core::FieldAccessTypedExprPtr bigintField(const std::string& name) {
    return std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), name);
  }
  core::PlanNodePtr
  app(core::PlanNodePtr source, Kind input, std::optional<Kind> output) {
    return std::make_shared<AppNode>(
        "app",
        std::vector<core::PlanNodePtr>{source},
        source->outputType(),
        CudfPlanNodeTraits{{input}, output});
  }
  size_t count(const core::PlanNodePtr& node, std::string_view name) {
    size_t result = node->name() == name;
    for (const auto& source : node->sources()) {
      result += count(source, name);
    }
    return result;
  }
  void check(const core::PlanNodePtr& plan, const RowVectorPtr& expected) {
    AssertQueryBuilder(plan).queryCtx(queryCtx_).maxDrivers(4).assertResults(
        expected);
  }
  std::optional<CudfConfig> saved_;
  std::shared_ptr<core::QueryCtx> queryCtx_;
  RowVectorPtr input_;
};

TEST_F(PhysicalPlanTest, representations) {
  // A descriptor-backed node between explicit conversions validates and runs.
  auto upload = std::make_shared<CudfFromVeloxNode>("upload", values());
  auto plan = std::make_shared<CudfToVeloxNode>(
      "download", app(upload, Kind::kCudf, Kind::kCudf));
  validateCudfPlan(plan, *queryCtx_);
  check(plan, input_);

  VELOX_ASSERT_THROW(
      validateCudfPlan(
          std::make_shared<NativeGpuNode>("native", values()),
          *queryCtx_,
          Kind::kCudf),
      "Vector representation mismatch: source 0 of NativeGpuForward (native), node takes cuDF vectors, source produces Velox vectors");
  VELOX_ASSERT_THROW(
      validateCudfPlan(upload, *queryCtx_),
      "Plan output does not match the requested task representation: task takes Velox vectors, plan produces cuDF vectors");
  auto merge = std::make_shared<core::MergeExchangeNode>(
      "merge",
      input_->rowType(),
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "k")},
      std::vector<core::SortOrder>{core::SortOrder(true, false)},
      core::ShuffleOptions{
          .transportKind = std::string{core::TransportKind::kUcx}});
  VELOX_ASSERT_THROW(
      validateCudfPlan(merge, *queryCtx_, Kind::kCudf),
      "requires an explicit Exchange and CudfOrderBy");
}

// A plan is valid for the session settings of the QueryCtx it is validated
// with, which may differ from the ones it was built with.
TEST_F(PhysicalPlanTest, sessionSettings) {
  // The cuDF cast from VARCHAR is a Presto function.
  registerPrestoFunctions(CudfConfig::getInstance().functionNamePrefix);
  SCOPE_EXIT {
    unregisterFunctions();
  };
  auto data = makeRowVector(
      {"k", "s"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeFlatVector<std::string>({"1", "2", "3"})});
  auto legacyCastCtx = core::QueryCtx::create(
      executor_.get(),
      core::QueryConfig({{core::QueryConfig::kLegacyCast, "true"}}));

  // cuDF parses a VARCHAR the way CAST does without legacy_cast.
  {
    auto cudfPlan = rewrite(
        PlanBuilder()
            .values({data})
            .project({"cast(s as bigint) AS v"})
            .planNode());
    ASSERT_EQ(count(cudfPlan, "CudfFilterProject"), 1);
    validateCudfPlan(cudfPlan, *queryCtx_);
    VELOX_ASSERT_USER_THROW(
        validateCudfPlan(cudfPlan, *legacyCastCtx),
        "cuDF cannot run plan node: CudfFilterProject (1): FilterProject projections cannot be evaluated by cuDF");
  }
  {
    auto cudfPlan = rewrite(
        PlanBuilder()
            .values({data})
            .filter("cast(s as bigint) > 1")
            .planNode());
    ASSERT_EQ(count(cudfPlan, "CudfFilterProject"), 1);
    validateCudfPlan(cudfPlan, *queryCtx_);
    VELOX_ASSERT_USER_THROW(
        validateCudfPlan(cudfPlan, *legacyCastCtx),
        "cuDF cannot run plan node: CudfFilterProject (1): FilterProject filter cannot be evaluated by cuDF");
  }

  // A join filter is checked too. cuDF does not run a cast from VARCHAR in a
  // join filter under any session settings.
  {
    using Keys = std::vector<core::FieldAccessTypedExprPtr>;
    auto generator = std::make_shared<core::PlanNodeIdGenerator>();
    auto probe = PlanBuilder(generator).values({data}).planNode();
    auto build =
        PlanBuilder(generator)
            .values({makeRowVector({"u"}, {makeFlatVector<int64_t>({1})})})
            .planNode();
    auto key = std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "k");
    auto buildKey = std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "u");
    auto join = std::make_shared<CudfHashJoinNode>(
        "join",
        std::make_shared<CudfFromVeloxNode>("probe-upload", probe),
        std::make_shared<CudfFromVeloxNode>("build-upload", build),
        data->rowType(),
        core::JoinType::kInner,
        /*nullAware=*/false,
        Keys{key},
        Keys{buildKey},
        std::make_shared<core::CastTypedExpr>(
            BOOLEAN(),
            std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "s"),
            /*isTryCast=*/false));
    VELOX_ASSERT_USER_THROW(
        validateCudfPlan(
            std::make_shared<CudfToVeloxNode>("download", join), *queryCtx_),
        "cuDF cannot run plan node: CudfHashJoin (join): HashJoin join filter cannot be evaluated by cuDF");

    // So is the condition of a nested loop join.
    auto nestedLoopJoin = std::make_shared<CudfNestedLoopJoinNode>(
        "nested-loop-join",
        std::make_shared<CudfFromVeloxNode>("nlj-probe-upload", probe),
        std::make_shared<CudfFromVeloxNode>("nlj-build-upload", build),
        data->rowType(),
        core::JoinType::kInner,
        std::make_shared<core::CastTypedExpr>(
            BOOLEAN(),
            std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "s"),
            /*isTryCast=*/false));
    VELOX_ASSERT_USER_THROW(
        validateCudfPlan(
            std::make_shared<CudfToVeloxNode>("download", nestedLoopJoin),
            *queryCtx_),
        "cuDF cannot run plan node: CudfNestedLoopJoin (nested-loop-join): NestedLoopJoin filter cannot be evaluated by cuDF");
  }

  // cuDF has no variance aggregate.
  {
    core::AggregationNode::Aggregate variance;
    variance.call = std::make_shared<core::CallTypedExpr>(
        DOUBLE(),
        std::vector<core::TypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "k")},
        "variance");
    variance.rawInputTypes = {BIGINT()};
    auto aggregation = std::make_shared<CudfAggregationNode>(
        "aggregation",
        std::make_shared<CudfFromVeloxNode>("upload", values()),
        core::AggregationNode::Step::kSingle,
        std::vector<core::FieldAccessTypedExprPtr>{},
        std::vector<std::string>{"v"},
        std::vector<core::AggregationNode::Aggregate>{variance},
        /*ignoreNullKeys=*/false);
    VELOX_ASSERT_USER_THROW(
        validateCudfPlan(
            std::make_shared<CudfToVeloxNode>("download", aggregation),
            *queryCtx_),
        "cuDF cannot run plan node: CudfAggregation (aggregation): Aggregation cannot be evaluated by cuDF");
  }
}

TEST_F(PhysicalPlanTest, conversionTypes) {
  auto data = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({1}),
       makeMapVector<int64_t, int64_t>({{{1, 10}}})});
  auto values = PlanBuilder().values({data}).planNode();

  VELOX_ASSERT_USER_THROW(
      validateCudfPlan(
          std::make_shared<CudfToVeloxNode>(
              "download",
              std::make_shared<CudfFromVeloxNode>("upload", values)),
          *queryCtx_),
      "Unsupported cuDF conversion type: plan node upload");

  // The node of the application produces cuDF vectors, and the task needs
  // Velox vectors.
  VELOX_ASSERT_USER_THROW(
      rewrite(app(values, Kind::kVelox, Kind::kCudf)),
      "across a cuDF boundary: AppForward (app)");
}

TEST_F(PhysicalPlanTest, conversionStats) {
  // The driver adapter names its implicit conversions after the node they
  // serve, with these suffixes, and reports their statistics under that
  // node. A conversion node of a plan keeps its own ID.
  auto upload =
      std::make_shared<CudfFromVeloxNode>("scan-from-velox", values());
  auto download = std::make_shared<CudfToVeloxNode>("scan-to-velox", upload);
  std::shared_ptr<exec::Task> task;
  AssertQueryBuilder(download).queryCtx(queryCtx_).copyResults(pool(), task);

  const auto stats = exec::toPlanStats(task->taskStats());
  EXPECT_EQ(stats.count("scan"), 0);
  ASSERT_EQ(stats.count("scan-from-velox"), 1);
  EXPECT_EQ(
      stats.at("scan-from-velox").operatorStats.count("CudfFromVelox"), 1);
  ASSERT_EQ(stats.count("scan-to-velox"), 1);
  EXPECT_EQ(stats.at("scan-to-velox").operatorStats.count("CudfToVelox"), 1);
}

TEST_F(PhysicalPlanTest, driverAdapterEnabled) {
  unregisterCudf();
  CudfConfig::getInstance().driverAdapterEnabled = true;
  registerCudf();
  auto plan = std::make_shared<CudfToVeloxNode>(
      "download", std::make_shared<CudfFromVeloxNode>("upload", values()));
  VELOX_ASSERT_USER_THROW(
      AssertQueryBuilder(plan).queryCtx(queryCtx_).copyResults(pool()),
      "Disable cudf.driver_adapter_enabled before executing cuDF plans");
}

TEST_F(PhysicalPlanTest, rewriterPreconditions) {
  auto plan = values();
  unregisterCudf();
  VELOX_ASSERT_USER_THROW(
      rewrite(plan), "cuDF must be registered before rewriting a plan");

  CudfConfig::getInstance().driverAdapterEnabled = true;
  registerCudf();
  VELOX_ASSERT_USER_THROW(
      rewrite(plan),
      "cudf.driver_adapter_enabled must be false to rewrite a plan for cuDF");
}

// A subclass of a built-in cuDF plan node may add behaviour that the built-in
// operator does not have, so the built-in translator leaves it to the
// translator of its owner.
TEST_F(PhysicalPlanTest, builtInSubclass) {
  class CustomLimitNode final : public CudfLimitNode {
   public:
    using CudfLimitNode::CudfLimitNode;
  };
  auto upload = std::make_shared<CudfFromVeloxNode>("upload", values());
  auto limit = std::make_shared<CustomLimitNode>(
      "limit", upload, 0, 1, /*isPartial=*/false);
  auto plan = std::make_shared<CudfToVeloxNode>("download", limit);
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).queryCtx(queryCtx_).copyResults(pool()),
      "Unsupported plan node: -- CudfLimit[limit]");
}

TEST_F(PhysicalPlanTest, details) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({10, 20})});
  auto details = [&](const core::PlanNodePtr& plan, std::string_view name) {
    auto cudfPlan = rewrite(plan);
    const auto* node = core::PlanNode::findFirstNode(
        cudfPlan.get(),
        [&](const core::PlanNode* node) { return node->name() == name; });
    VELOX_CHECK_NOT_NULL(node, "{}", cudfPlan->toString(true, true));
    return node->toString(true, false);
  };
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto values = [&] { return PlanBuilder(ids).values({data}); };

  EXPECT_THAT(
      details(
          values().filter("c0 > 1").project({"c1 + 1 AS x"}).planNode(),
          "CudfFilterProject"),
      testing::AllOf(
          testing::HasSubstr("filter: gt("),
          testing::HasSubstr("expressions: (x:BIGINT, plus(")));
  EXPECT_THAT(
      details(
          values().singleAggregation({"c0"}, {"sum(c1) AS s"}).planNode(),
          "CudfAggregation"),
      testing::HasSubstr("SINGLE [c0] s := sum("));
  EXPECT_THAT(
      details(values().orderBy({"c1 DESC"}, false).planNode(), "CudfOrderBy"),
      testing::HasSubstr("FINAL c1 DESC NULLS LAST"));
  EXPECT_THAT(
      details(values().topN({"c1"}, 5, false).planNode(), "CudfTopN"),
      testing::HasSubstr("FINAL 5 c1 ASC NULLS LAST"));
  EXPECT_THAT(
      details(
          values()
              .hashJoin(
                  {"c0"},
                  {"u0"},
                  PlanBuilder(ids)
                      .values({data})
                      .project({"c0 AS u0", "c1 AS u1"})
                      .planNode(),
                  "c1 < u1",
                  {"c0", "u1"})
              .planNode(),
          "CudfHashJoin"),
      testing::AllOf(
          testing::HasSubstr("INNER c0=u0"),
          testing::HasSubstr("filter: lt(")));
}

TEST_F(PhysicalPlanTest, aggregationNode) {
  core::AggregationNode::Aggregate sum;
  sum.call = std::make_shared<core::CallTypedExpr>(
      BIGINT(),
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "k")},
      "sum");
  sum.rawInputTypes = {BIGINT()};
  auto source = std::make_shared<CudfFromVeloxNode>("upload", values());
  auto aggregation = std::make_shared<CudfAggregationNode>(
      "aggregation",
      source,
      core::AggregationNode::Step::kSingle,
      std::vector<core::FieldAccessTypedExprPtr>{},
      std::vector<std::string>{"s"},
      std::vector<core::AggregationNode::Aggregate>{sum},
      /*ignoreNullKeys=*/false);
  auto plan = std::make_shared<CudfToVeloxNode>("download", aggregation);
  validateCudfPlan(plan, *queryCtx_);
  check(plan, makeRowVector({"s"}, {makeFlatVector<int64_t>({6})}));
}

TEST_F(PhysicalPlanTest, localMerge) {
  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  auto left = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 3})});
  auto right = makeRowVector({"c0"}, {makeFlatVector<int64_t>({2, 4})});
  auto leftSource = std::make_shared<CudfFromVeloxNode>(
      "upload-left", PlanBuilder(generator).values({left}).planNode());
  auto rightSource = std::make_shared<CudfFromVeloxNode>(
      "upload-right", PlanBuilder(generator).values({right}).planNode());
  auto merge = std::make_shared<CudfLocalMergeNode>(
      "merge",
      std::vector<core::PlanNodePtr>{leftSource, rightSource},
      left->rowType(),
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0")},
      std::vector<core::SortOrder>{core::SortOrder(true, false)});
  auto plan = std::make_shared<CudfToVeloxNode>("download", merge);
  std::shared_ptr<exec::Task> task;
  auto results =
      AssertQueryBuilder(plan).maxDrivers(4).copyResults(pool(), task);
  // Compares the rows in order, which assertResults() does not.
  ::facebook::velox::test::assertEqualVectors(
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3, 4})}), results);
  EXPECT_EQ(task->taskStats().pipelineStats.size(), 3);
  int32_t numLocalMerges{0};
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      EXPECT_NE(op.operatorType, "LocalMerge");
      if (op.operatorType == "CudfLocalMerge") {
        ++numLocalMerges;
        EXPECT_EQ(op.numDrivers, 1);
      }
    }
  }
  EXPECT_EQ(numLocalMerges, 1);
}

TEST_F(PhysicalPlanTest, boundaryAdapterOrder) {
  // A driver adapter that claims every driver ends the adapter chain. One
  // registered before cuDF must not keep the cuDF local exchange operators
  // from being created.
  static const std::string kLabel{"claims-every-driver"};
  static std::atomic_int32_t numClaimed;
  numClaimed = 0;
  unregisterCudf();
  exec::DriverFactory::registerAdapter(
      {kLabel, {}, [](const exec::DriverFactory&, exec::Driver&) {
         ++numClaimed;
         return true;
       }});
  SCOPE_EXIT {
    std::erase_if(exec::DriverFactory::adapters, [](const auto& adapter) {
      return adapter.label == kLabel;
    });
  };
  registerCudf();

  auto data = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})});
  auto merge = std::make_shared<CudfLocalMergeNode>(
      "merge",
      std::vector<core::PlanNodePtr>{std::make_shared<CudfFromVeloxNode>(
          "upload", PlanBuilder().values({data}).planNode())},
      data->rowType(),
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0")},
      std::vector<core::SortOrder>{core::kAscNullsLast});
  std::shared_ptr<exec::Task> task;
  auto results =
      AssertQueryBuilder(std::make_shared<CudfToVeloxNode>("download", merge))
          .copyResults(pool(), task);
  ::facebook::velox::test::assertEqualVectors(data, results);
  const auto stats = task->taskStats().operatorStats();
  EXPECT_EQ(stats.count("CudfLocalMerge"), 1);
  EXPECT_EQ(stats.count("LocalMerge"), 0);
  // The adapters after the boundary adapter still run.
  EXPECT_GT(numClaimed, 0);
}

TEST_F(PhysicalPlanTest, sortArguments) {
  const auto source = upload();
  const auto key = bigintField("k");
  auto orderBy = [&](Keys keys, Orders orders) {
    return std::make_shared<CudfOrderByNode>(
        "sort",
        source,
        std::move(keys),
        std::move(orders),
        /*isPartial=*/false);
  };
  auto topN = [&](Keys keys, Orders orders, int32_t count) {
    return std::make_shared<CudfTopNNode>(
        "topn",
        source,
        std::move(keys),
        std::move(orders),
        count,
        /*isPartial=*/false);
  };

  VELOX_ASSERT_USER_THROW(
      orderBy({}, {}), "CudfOrderBy must specify sorting keys");
  VELOX_ASSERT_USER_THROW(
      orderBy({key}, {}),
      "Number of sorting keys and sorting orders in CudfOrderBy must be the same");
  VELOX_ASSERT_USER_THROW(
      orderBy({nullptr}, {core::kAscNullsLast}),
      "CudfOrderBy sorting keys must not be null");
  VELOX_ASSERT_USER_THROW(
      orderBy({key, key}, {core::kAscNullsLast, core::kAscNullsLast}),
      "CudfOrderBy must specify unique sorting keys. Found duplicate key: k");

  VELOX_ASSERT_USER_THROW(
      topN({}, {}, 1), "CudfTopN must specify sorting keys");
  VELOX_ASSERT_USER_THROW(
      topN({key}, {}, 1),
      "Number of sorting keys and sorting orders in CudfTopN must be the same");
  VELOX_ASSERT_USER_THROW(
      topN({key, key}, {core::kAscNullsLast, core::kAscNullsLast}, 1),
      "CudfTopN must specify unique sorting keys. Found duplicate key: k");
  VELOX_ASSERT_USER_THROW(
      topN({key}, {core::kAscNullsLast}, 0),
      "CudfTopN must specify greater than zero number of rows to keep");

  // A sort keeps the columns of its source, as the core nodes do: it takes no
  // output type.
  EXPECT_EQ(
      orderBy({key}, {core::kAscNullsLast})->outputType(),
      source->outputType());
  EXPECT_EQ(
      topN({key}, {core::kAscNullsLast}, 1)->outputType(),
      source->outputType());
}

TEST_F(PhysicalPlanTest, localMergeArguments) {
  const auto source = upload();
  const auto key = bigintField("k");
  const auto type = input_->rowType();
  auto localMerge = [&](std::vector<core::PlanNodePtr> sources,
                        RowTypePtr outputType,
                        Keys keys) {
    Orders orders(keys.size(), core::kAscNullsLast);
    return std::make_shared<CudfLocalMergeNode>(
        "merge",
        std::move(sources),
        std::move(outputType),
        std::move(keys),
        std::move(orders));
  };
  VELOX_ASSERT_USER_THROW(
      localMerge({}, type, {key}),
      "CudfLocalMerge must have at least one source");
  VELOX_ASSERT_USER_THROW(
      localMerge({nullptr}, type, {key}),
      "CudfLocalMerge sources must not be null");
  VELOX_ASSERT_USER_THROW(
      localMerge({source}, nullptr, {key}),
      "CudfLocalMerge must have an output type");
  VELOX_ASSERT_USER_THROW(
      localMerge({source}, type, {nullptr}),
      "CudfLocalMerge sorting keys must not be null");
  EXPECT_NE(localMerge({source}, type, {key}), nullptr);
}

TEST_F(PhysicalPlanTest, replacementSources) {
  const auto source = upload();
  const auto key = bigintField("k");
  const auto buildSource = buildUpload();
  const auto buildKey = bigintField("u");
  // A sort keeps the columns of its source, so a replaced source must have
  // the type of the first one.
  const auto sort = std::make_shared<CudfOrderByNode>(
      "sort",
      source,
      Keys{key},
      Orders{core::kAscNullsLast},
      /*isPartial=*/false);
  const auto limited = std::make_shared<CudfTopNNode>(
      "topn",
      source,
      Keys{key},
      Orders{core::kAscNullsLast},
      /*count=*/1,
      /*isPartial=*/false);

  const std::vector<core::PlanNodePtr> sameType{
      std::make_shared<CudfFromVeloxNode>(
          "same-upload",
          PlanBuilder()
              .values({makeRowVector({"k"}, {makeFlatVector<int64_t>({1})})})
              .planNode())};
  EXPECT_EQ(sort->withSources(sameType)->sources(), sameType);
  EXPECT_EQ(limited->withSources(sameType)->sources(), sameType);

  const std::vector<core::PlanNodePtr> otherType{
      std::make_shared<CudfFromVeloxNode>(
          "other-upload",
          PlanBuilder()
              .values({makeRowVector({"x"}, {makeFlatVector<int64_t>({1})})})
              .planNode())};
  VELOX_ASSERT_USER_THROW(
      sort->withSources(otherType),
      "CudfOrderBy must keep the type of its source: ROW<k:BIGINT>, new source has ROW<x:BIGINT>");
  VELOX_ASSERT_USER_THROW(
      limited->withSources(otherType),
      "CudfTopN must keep the type of its source: ROW<k:BIGINT>, new source has ROW<x:BIGINT>");

  // Rebuilding checks the same for every kind of node, here one that has
  // its own withSources().
  const core::PlanNodePtr download =
      std::make_shared<CudfToVeloxNode>("download", source);
  EXPECT_EQ(
      detail::rebuildCustomCudfPlanNode(download, sameType)->sources(),
      sameType);
  VELOX_ASSERT_USER_THROW(
      detail::rebuildCustomCudfPlanNode(download, otherType),
      "Rebuilding a plan node must keep the type of each source: CudfToVelox (download), source 0 is ROW<k:BIGINT>, new source has ROW<x:BIGINT>");
  VELOX_ASSERT_USER_THROW(
      detail::rebuildCustomCudfPlanNode(download, {}),
      "Rebuilding a plan node must keep its number of sources: CudfToVelox (download)");
  VELOX_ASSERT_USER_THROW(
      detail::rebuildCustomCudfPlanNode(download, {nullptr}),
      "Rebuilding a plan node must not use a null source: CudfToVelox (download)");

  // So does withSources() of the nodes that do not derive from the unary
  // base class, for each of their sources.
  const auto hostSource = [&](const std::string& name) {
    return PlanBuilder()
        .values({makeRowVector({name}, {makeFlatVector<int64_t>({1})})})
        .planNode();
  };
  const auto localPartition = CudfLocalPartitionNode::create(
      *std::dynamic_pointer_cast<const core::LocalPartitionNode>(
          PlanBuilder().values({input_}).localPartition({}).planNode()),
      {source});
  const auto localMerge = std::make_shared<CudfLocalMergeNode>(
      "merge",
      std::vector<core::PlanNodePtr>{source},
      source->outputType(),
      Keys{key},
      Orders{core::kAscNullsLast});
  const auto hashJoin = std::make_shared<CudfHashJoinNode>(
      "join",
      source,
      buildSource,
      source->outputType(),
      core::JoinType::kLeftSemiFilter,
      /*nullAware=*/false,
      Keys{key},
      Keys{buildKey},
      /*filter=*/nullptr);
  const auto nestedLoopJoin = std::make_shared<CudfNestedLoopJoinNode>(
      "nested-loop-join",
      source,
      buildSource,
      source->outputType(),
      core::JoinType::kInner,
      /*joinCondition=*/nullptr);
  const auto fromVelox =
      std::make_shared<CudfFromVeloxNode>("upload", values());
  struct Case {
    // Name and ID of the node, as error messages show them.
    std::string label;
    // Sources of the types the node was built over, and one of another type.
    std::vector<core::PlanNodePtr> same;
    core::PlanNodePtr other;
    std::function<core::PlanNodePtr(std::vector<core::PlanNodePtr>)>
        withSources;
  };
  const std::vector<Case> cases{
      {"CudfFromVelox (upload)",
       {hostSource("k")},
       hostSource("x"),
       [&](auto sources) {
         return fromVelox->withSources(std::move(sources));
       }},
      {"CudfToVelox (download)",
       {sameType[0]},
       otherType[0],
       [&](auto sources) {
         return std::make_shared<CudfToVeloxNode>("download", source)
             ->withSources(std::move(sources));
       }},
      {"CudfHashJoin (join)",
       {sameType[0], buildSource},
       otherType[0],
       [&](auto sources) { return hashJoin->withSources(std::move(sources)); }},
      {"CudfNestedLoopJoin (nested-loop-join)",
       {sameType[0], buildSource},
       otherType[0],
       [&](auto sources) {
         return nestedLoopJoin->withSources(std::move(sources));
       }},
      {"CudfLocalMerge (merge)",
       {sameType[0]},
       otherType[0],
       [&](auto sources) {
         return localMerge->withSources(std::move(sources));
       }},
      {fmt::format("CudfLocalPartition ({})", localPartition->id()),
       {sameType[0]},
       otherType[0],
       [&](auto sources) {
         return localPartition->withSources(std::move(sources));
       }},
  };
  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.label);
    const auto& sources = testCase.same;
    EXPECT_EQ(testCase.withSources(sources)->sources(), sources);

    for (size_t i = 0; i < sources.size(); ++i) {
      auto replaced = sources;
      replaced[i] = testCase.other;
      VELOX_ASSERT_USER_THROW(
          testCase.withSources(replaced),
          fmt::format(
              "Rebuilding a plan node must keep the type of each source: {}, source {} is {}, new source has ROW<x:BIGINT>",
              testCase.label,
              i,
              sources[i]->outputType()->toString()));
      replaced[i] = nullptr;
      VELOX_ASSERT_USER_THROW(
          testCase.withSources(replaced),
          fmt::format(
              "Rebuilding a plan node must not use a null source: {}",
              testCase.label));
    }
    VELOX_ASSERT_USER_THROW(
        testCase.withSources({}),
        fmt::format(
            "Rebuilding a plan node must keep its number of sources: {}",
            testCase.label));
  }
}

TEST_F(PhysicalPlanTest, limitArguments) {
  const auto source = upload();
  // The cuDF limit operator would neither take input nor finish with a count
  // of zero.
  auto limit = [&](int64_t count) {
    return std::make_shared<CudfLimitNode>(
        "limit",
        source,
        /*offset=*/0,
        count,
        /*isPartial=*/false);
  };
  VELOX_ASSERT_USER_THROW(
      limit(0),
      "CudfLimit must specify greater than zero number of rows to keep");
  VELOX_ASSERT_USER_THROW(
      limit(-1),
      "CudfLimit must specify greater than zero number of rows to keep");
  EXPECT_NE(limit(1), nullptr);
  EXPECT_EQ(*limit(1)->outputType(), *input_->rowType());
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfLimitNode>("limit", nullptr, 0, 1, false),
      "CudfLimit must have a source");
}

TEST_F(PhysicalPlanTest, filterProjectArguments) {
  const auto source = upload();
  const auto key = bigintField("k");
  // The filter, the projections and their plan node IDs have to agree with
  // each other and with the output type.
  using Id = std::optional<core::PlanNodeId>;
  using Exprs = std::vector<core::TypedExprPtr>;
  const core::TypedExprPtr noFilter;
  const core::TypedExprPtr filter =
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto filterProject = [&](RowTypePtr outputType,
                           Id filterId,
                           Id projectId,
                           core::TypedExprPtr filter,
                           Exprs projections,
                           bool lazyDereference = false) {
    return std::make_shared<CudfFilterProjectNode>(
        "filter-project",
        source,
        std::move(outputType),
        std::move(filterId),
        std::move(projectId),
        std::move(filter),
        std::move(projections),
        lazyDereference);
  };
  const auto oneColumn = input_->rowType();
  const auto twoColumns = ROW({"k", "k2"}, BIGINT());
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, {}, {}, noFilter, {}),
      "CudfFilterProject must have a filter or a project node ID");
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, {}, "project", filter, {key}),
      "CudfFilterProject filter must come with a filter node ID");
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, "filter", "project", noFilter, {key}),
      "CudfFilterProject filter node ID must come with a filter");
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, "filter", {}, key, {}),
      "CudfFilterProject filter must be BOOLEAN: BIGINT");
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, "filter", {}, filter, {key}),
      "CudfFilterProject projections must come with a project node ID");
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, {}, "project", noFilter, {key, key}),
      "CudfFilterProject must have one projection for each output column");
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, {}, "project", noFilter, {nullptr}),
      "CudfFilterProject projections must not be null");
  VELOX_ASSERT_USER_THROW(
      filterProject(ROW("k", DOUBLE()), {}, "project", noFilter, {key}),
      "CudfFilterProject projection must have the type of its output column: k is DOUBLE, got BIGINT");
  VELOX_ASSERT_USER_THROW(
      filterProject(twoColumns, "filter", {}, filter, {}),
      "CudfFilterProject without projections must keep the type of its source");
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, "filter", "project", filter, {key}, true),
      "CudfFilterProject lazy dereference must not have a filter");
  VELOX_ASSERT_USER_THROW(
      filterProject(oneColumn, "filter", {}, filter, {}, true),
      "CudfFilterProject lazy dereference must be a projection");
  VELOX_ASSERT_USER_THROW(
      filterProject(nullptr, {}, "project", noFilter, {key}),
      "CudfFilterProject must have an output type");
  EXPECT_NE(filterProject(oneColumn, "filter", {}, filter, {}), nullptr);
  EXPECT_NE(
      filterProject(twoColumns, {}, "project", noFilter, {key, key}), nullptr);
  EXPECT_NE(
      filterProject(oneColumn, "filter", "project", filter, {key}), nullptr);
  EXPECT_NE(
      filterProject(oneColumn, {}, "project", noFilter, {key}, true), nullptr);
}

TEST_F(PhysicalPlanTest, hashJoinArguments) {
  const auto source = upload();
  const auto key = bigintField("k");
  const auto buildSource = buildUpload();
  const auto buildKey = bigintField("u");
  // The placement rules of a hash join that need no QueryCtx.
  auto hashJoin = [&](core::JoinType joinType, bool nullAware, bool filter) {
    return std::make_shared<CudfHashJoinNode>(
        "join",
        source,
        buildSource,
        input_->rowType(),
        joinType,
        nullAware,
        Keys{key},
        Keys{buildKey},
        filter ? std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true)
               : core::TypedExprPtr{});
  };
  VELOX_ASSERT_USER_THROW(
      hashJoin(core::JoinType::kAnti, true, true),
      "HashJoin null-aware anti join with filter not implemented");
  EXPECT_NE(hashJoin(core::JoinType::kAnti, true, false), nullptr);
  EXPECT_NE(hashJoin(core::JoinType::kAnti, false, true), nullptr);
  VELOX_ASSERT_USER_THROW(
      hashJoin(core::JoinType::kRightSemiProject, false, false),
      "HashJoin unsupported join type: RIGHT SEMI (PROJECT)");

  // The join keys are columns of the two sources, as many on each side, with
  // matching types.
  auto hashJoinOn = [&](Keys leftKeys, Keys rightKeys) {
    return std::make_shared<CudfHashJoinNode>(
        "join",
        source,
        buildSource,
        input_->rowType(),
        core::JoinType::kInner,
        /*nullAware=*/false,
        std::move(leftKeys),
        std::move(rightKeys),
        /*filter=*/nullptr);
  };
  auto missingKey = bigintField("x");
  auto varcharKey =
      std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "u");
  VELOX_ASSERT_USER_THROW(
      hashJoinOn({}, {}), "CudfHashJoin must have at least one join key");
  VELOX_ASSERT_USER_THROW(
      hashJoinOn({key}, {buildKey, buildKey}),
      "CudfHashJoin must have the same number of join keys on the probe and build sides");
  VELOX_ASSERT_USER_THROW(
      hashJoinOn({nullptr}, {buildKey}),
      "CudfHashJoin join keys must not be null");
  VELOX_ASSERT_USER_THROW(
      hashJoinOn({key}, {nullptr}), "CudfHashJoin join keys must not be null");
  VELOX_ASSERT_USER_THROW(
      hashJoinOn({missingKey}, {buildKey}),
      "CudfHashJoin probe key not found in the probe source: x");
  VELOX_ASSERT_USER_THROW(
      hashJoinOn({key}, {missingKey}),
      "CudfHashJoin build key not found in the build source: x");
  VELOX_ASSERT_USER_THROW(
      hashJoinOn({key}, {varcharKey}),
      "CudfHashJoin join key types on the probe and build sides must match: k is BIGINT, u is VARCHAR");
  EXPECT_NE(hashJoinOn({key}, {buildKey}), nullptr);

  // The same rules as core::HashJoinNode has for a null-aware join. The
  // operator implements the null handling for one key.
  auto nullAwareHashJoin =
      [&](core::JoinType joinType, Keys keys, RowTypePtr outputType) {
        return std::make_shared<CudfHashJoinNode>(
            "join",
            source,
            buildSource,
            std::move(outputType),
            joinType,
            /*nullAware=*/true,
            keys,
            Keys(keys.size(), buildKey),
            /*filter=*/nullptr);
      };
  VELOX_ASSERT_USER_THROW(
      nullAwareHashJoin(core::JoinType::kInner, {key}, input_->rowType()),
      "CudfHashJoin null-aware flag is supported only for semi project and anti joins: INNER");
  VELOX_ASSERT_USER_THROW(
      nullAwareHashJoin(core::JoinType::kAnti, {key, key}, input_->rowType()),
      "CudfHashJoin null-aware joins allow only one join key");
  EXPECT_NE(
      nullAwareHashJoin(
          core::JoinType::kLeftSemiProject,
          {key},
          ROW({{"k", BIGINT()}, {"match", BOOLEAN()}})),
      nullptr);

  // Each output column of a join is a column of exactly one source, of a
  // side that the join type keeps.
  auto hashJoinTo = [&](core::JoinType joinType, RowTypePtr outputType) {
    return std::make_shared<CudfHashJoinNode>(
        "join",
        source,
        buildSource,
        std::move(outputType),
        joinType,
        /*nullAware=*/false,
        Keys{key},
        Keys{buildKey},
        /*filter=*/nullptr);
  };
  EXPECT_NE(
      hashJoinTo(core::JoinType::kInner, ROW({"u", "k"}, BIGINT())), nullptr);
  VELOX_ASSERT_USER_THROW(
      hashJoinTo(core::JoinType::kInner, ROW("x", BIGINT())),
      "CudfHashJoin output column must be a column of a source that the join type keeps: x");
  VELOX_ASSERT_USER_THROW(
      hashJoinTo(core::JoinType::kLeftSemiFilter, ROW("u", BIGINT())),
      "CudfHashJoin output column must be a column of a source that the join type keeps: u");
  VELOX_ASSERT_USER_THROW(
      hashJoinTo(core::JoinType::kInner, ROW("k", VARCHAR())),
      "CudfHashJoin output column must have the type of its source column: k is VARCHAR, the source has BIGINT");
  VELOX_ASSERT_USER_THROW(
      hashJoinTo(core::JoinType::kLeftSemiProject, ROW({"k", "m"}, BIGINT())),
      "CudfHashJoin match column must be BOOLEAN: m is BIGINT");
  VELOX_ASSERT_USER_THROW(
      hashJoinTo(
          core::JoinType::kLeftSemiProject,
          ROW({{"k", BIGINT()}, {"u", BOOLEAN()}})),
      "CudfHashJoin match column must not have the name of a build column: u");
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfHashJoinNode>(
          "join",
          source,
          source,
          input_->rowType(),
          core::JoinType::kInner,
          /*nullAware=*/false,
          Keys{key},
          Keys{key},
          /*filter=*/nullptr),
      "CudfHashJoin output column must not be a column of both sources: k");
  VELOX_ASSERT_USER_THROW(
      hashJoinTo(
          core::JoinType::kLeftSemiProject,
          ROW({{"u", BIGINT()}, {"k", BOOLEAN()}})),
      "CudfHashJoin match column must not have the name of a probe column: k");
  VELOX_ASSERT_USER_THROW(
      hashJoinTo(core::JoinType::kRightSemiFilter, ROW("k", BIGINT())),
      "CudfHashJoin output column must be a column of a source that the join type keeps: k");
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfHashJoinNode>(
          "join",
          nullptr,
          buildSource,
          input_->rowType(),
          core::JoinType::kInner,
          /*nullAware=*/false,
          Keys{key},
          Keys{buildKey},
          /*filter=*/nullptr),
      "CudfHashJoin must have a probe source");
}

TEST_F(PhysicalPlanTest, nestedLoopJoinArguments) {
  const auto source = upload();
  const auto buildSource = buildUpload();
  auto nestedLoopJoin = [&](core::JoinType joinType) {
    return std::make_shared<CudfNestedLoopJoinNode>(
        "join",
        source,
        buildSource,
        input_->rowType(),
        joinType,
        /*joinCondition=*/nullptr);
  };
  VELOX_ASSERT_USER_THROW(
      nestedLoopJoin(core::JoinType::kAnti),
      "NestedLoopJoin unsupported join type: ANTI");
  VELOX_ASSERT_USER_THROW(
      nestedLoopJoin(core::JoinType::kLeftSemiFilter),
      "NestedLoopJoin unsupported join type: LEFT SEMI (FILTER)");
  EXPECT_NE(nestedLoopJoin(core::JoinType::kInner), nullptr);
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfNestedLoopJoinNode>(
          "join",
          source,
          buildSource,
          ROW("x", BIGINT()),
          core::JoinType::kInner,
          /*joinCondition=*/nullptr),
      "CudfNestedLoopJoin output column must be a column of a source that the join type keeps: x");
  // The core nested loop join accepts a left semi project join that
  // outputs build columns. The cuDF operator does not fill them, so the
  // rewriter leaves such a join on the CPU.
  const auto semiProjectType =
      ROW({{"k", BIGINT()}, {"u", BIGINT()}, {"m", BOOLEAN()}});
  EXPECT_EQ(
      CudfNestedLoopJoinNode::unsupportedReason(
          core::JoinType::kLeftSemiProject,
          buildSource->outputType(),
          semiProjectType),
      "NestedLoopJoin left semi project join cannot output build columns: u");
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfNestedLoopJoinNode>(
          "join",
          source,
          buildSource,
          semiProjectType,
          core::JoinType::kLeftSemiProject,
          /*joinCondition=*/nullptr),
      "NestedLoopJoin left semi project join cannot output build columns: u");
  EXPECT_NE(
      std::make_shared<CudfNestedLoopJoinNode>(
          "join",
          source,
          buildSource,
          ROW({{"k", BIGINT()}, {"m", BOOLEAN()}}),
          core::JoinType::kLeftSemiProject,
          /*joinCondition=*/nullptr),
      nullptr);
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfNestedLoopJoinNode>(
          "join",
          nullptr,
          buildSource,
          input_->rowType(),
          core::JoinType::kInner,
          /*joinCondition=*/nullptr),
      "CudfNestedLoopJoin must have a probe source");
}

TEST_F(PhysicalPlanTest, topNRowNumberArguments) {
  const auto source = upload();
  const auto key = bigintField("k");
  // rank and dense_rank compare the keys for equality. row_number does not.
  using RankFunction = core::TopNRowNumberNode::RankFunction;
  auto arrayKey =
      std::make_shared<core::FieldAccessTypedExpr>(ARRAY(BIGINT()), "a");
  const auto customType =
      ::facebook::velox::test::BIGINT_TYPE_WITH_CUSTOM_COMPARISON();
  auto customKey =
      std::make_shared<core::FieldAccessTypedExpr>(customType, "c");
  // A source that has the sorting keys used below.
  auto arrayInput = makeRowVector(
      {"k", "a", "c"},
      {makeFlatVector<int64_t>({3, 1, 2}),
       makeArrayVector<int64_t>({{1}, {2}, {3}}),
       makeFlatVector<int64_t>({1, 2, 3}, customType)});
  auto arraySource = std::make_shared<CudfFromVeloxNode>(
      "array-upload", PlanBuilder().values({arrayInput}).planNode());
  auto topNRowNumber = [&](RankFunction rankFunction,
                           core::FieldAccessTypedExprPtr sortingKey) {
    return std::make_shared<CudfTopNRowNumberNode>(
        "topn-row-number",
        arraySource,
        rankFunction,
        Keys{},
        Keys{std::move(sortingKey)},
        Orders{core::kAscNullsLast},
        /*limit=*/1,
        /*rowNumberColumnName=*/std::nullopt);
  };
  VELOX_ASSERT_USER_THROW(
      topNRowNumber(RankFunction::kRank, arrayKey),
      "TopNRowNumber ranking function or key types are not supported by cuDF");
  VELOX_ASSERT_USER_THROW(
      topNRowNumber(RankFunction::kDenseRank, arrayKey),
      "TopNRowNumber ranking function or key types are not supported by cuDF");
  VELOX_ASSERT_USER_THROW(
      topNRowNumber(RankFunction::kRank, customKey),
      "TopNRowNumber ranking function or key types are not supported by cuDF");
  EXPECT_NE(topNRowNumber(RankFunction::kRowNumber, arrayKey), nullptr);
  EXPECT_NE(topNRowNumber(RankFunction::kRank, key), nullptr);

  auto topNRowNumberWith = [&](Keys sortingKeys, Orders orders, int32_t limit) {
    return std::make_shared<CudfTopNRowNumberNode>(
        "topn-row-number",
        source,
        RankFunction::kRowNumber,
        Keys{},
        std::move(sortingKeys),
        std::move(orders),
        limit,
        /*rowNumberColumnName=*/std::nullopt);
  };
  VELOX_ASSERT_USER_THROW(
      topNRowNumberWith({key}, {core::kAscNullsLast}, 0),
      "CudfTopNRowNumber must specify greater than zero number of rows to keep");
  VELOX_ASSERT_USER_THROW(
      topNRowNumberWith({}, {}, 1),
      "CudfTopNRowNumber must specify sorting keys");
  VELOX_ASSERT_USER_THROW(
      topNRowNumberWith({key}, {}, 1),
      "Number of sorting keys and sorting orders in CudfTopNRowNumber must be the same");

  // The operator merges batches on the partition keys followed by the sorting
  // keys, so a column cannot be in both.
  auto topNRowNumberOn = [&](Keys partitionKeys, Keys sortingKeys) {
    Orders orders(sortingKeys.size(), core::kAscNullsLast);
    return std::make_shared<CudfTopNRowNumberNode>(
        "topn-row-number",
        arraySource,
        RankFunction::kRowNumber,
        std::move(partitionKeys),
        std::move(sortingKeys),
        std::move(orders),
        /*limit=*/1,
        /*rowNumberColumnName=*/std::nullopt);
  };
  VELOX_ASSERT_USER_THROW(
      topNRowNumberOn({key, key}, {arrayKey}),
      "CudfTopNRowNumber partition keys must be unique. Found duplicate key: k");
  VELOX_ASSERT_USER_THROW(
      topNRowNumberOn({key}, {key}),
      "CudfTopNRowNumber sorting keys must be unique and not overlap with partition keys. Found duplicate key: k");
  VELOX_ASSERT_USER_THROW(
      topNRowNumberOn({}, {key, key}),
      "CudfTopNRowNumber sorting keys must be unique and not overlap with partition keys. Found duplicate key: k");
  VELOX_ASSERT_USER_THROW(
      topNRowNumberOn({nullptr}, {key}),
      "CudfTopNRowNumber keys must not be null");
  VELOX_ASSERT_USER_THROW(
      topNRowNumberOn({}, {nullptr}),
      "CudfTopNRowNumber keys must not be null");
  EXPECT_NE(topNRowNumberOn({key}, {arrayKey}), nullptr);

  // A TopNRowNumber appends a BIGINT column if it has a name for it.
  auto topNRowNumberNamed = [&](std::optional<std::string> name) {
    return std::make_shared<CudfTopNRowNumberNode>(
        "topn-row-number",
        source,
        RankFunction::kRowNumber,
        Keys{},
        Keys{key},
        Orders{core::kAscNullsLast},
        /*limit=*/1,
        std::move(name));
  };
  EXPECT_EQ(
      *topNRowNumberNamed("rn")->outputType(), *ROW({"k", "rn"}, BIGINT()));
  EXPECT_TRUE(topNRowNumberNamed("rn")->generateRowNumber());
  EXPECT_EQ(
      *topNRowNumberNamed(std::nullopt)->outputType(), *input_->rowType());
  EXPECT_FALSE(topNRowNumberNamed(std::nullopt)->generateRowNumber());
}

TEST_F(PhysicalPlanTest, localPartitionArguments) {
  const auto source = upload();
  auto localPartition = [&](core::PartitionFunctionSpecPtr spec) {
    return std::make_shared<CudfLocalPartitionNode>(
        "local-partition",
        core::LocalPartitionNode::Type::kRepartition,
        std::move(spec),
        std::vector<core::PlanNodePtr>{source});
  };
  VELOX_ASSERT_USER_THROW(
      localPartition(std::make_shared<AppPartitionFunctionSpec>()),
      "LocalPartition partition spec is unsupported by cuDF: APP");
  EXPECT_NE(
      localPartition(std::make_shared<exec::RoundRobinPartitionFunctionSpec>()),
      nullptr);
  // CudfLocalPartition cannot drain at a barrier, unlike the core operator.
  EXPECT_FALSE(
      localPartition(std::make_shared<exec::RoundRobinPartitionFunctionSpec>())
          ->supportsBarrier());
}

TEST_F(PhysicalPlanTest, windowArguments) {
  const auto source = upload();
  const auto key = bigintField("k");
  // The window rules are the ones the rewriter applies to a core::WindowNode.
  auto window = [&](core::CallTypedExprPtr call,
                    Orders orders,
                    std::vector<std::string> names) {
    using Bound = core::WindowNode::BoundType;
    core::WindowNode::Function function{
        std::move(call),
        {core::WindowNode::WindowType::kRows,
         Bound::kUnboundedPreceding,
         nullptr,
         Bound::kCurrentRow,
         nullptr},
        /*ignoreNulls=*/false};
    return std::make_shared<CudfWindowNode>(
        "window",
        source,
        Keys{},
        Keys{key},
        std::move(orders),
        std::move(names),
        std::vector<core::WindowNode::Function>{std::move(function)},
        /*inputsSorted=*/false);
  };
  auto windowCall = [](const std::string& name) {
    return std::make_shared<core::CallTypedExpr>(
        BIGINT(), std::vector<core::TypedExprPtr>{}, name);
  };
  VELOX_ASSERT_USER_THROW(
      window(windowCall("ntile"), {core::kAscNullsLast}, {"w"}),
      "Unsupported window function: ntile");
  VELOX_ASSERT_USER_THROW(
      window(windowCall("row_number"), {}, {"w"}),
      "Window must have one sorting order per sorting key: 1 keys, 0 orders");
  VELOX_ASSERT_USER_THROW(
      window(windowCall("row_number"), {core::kAscNullsLast}, {}),
      "Number of window column names and window functions in CudfWindow must be the same");
  EXPECT_EQ(
      *window(windowCall("row_number"), {core::kAscNullsLast}, {"w"})
           ->outputType(),
      *ROW({"k", "w"}, BIGINT()));

  auto windowOn = [&](Keys partitionKeys, Keys sortingKeys) {
    Orders orders(sortingKeys.size(), core::kAscNullsLast);
    return std::make_shared<CudfWindowNode>(
        "window",
        source,
        std::move(partitionKeys),
        std::move(sortingKeys),
        std::move(orders),
        std::vector<std::string>{},
        std::vector<core::WindowNode::Function>{},
        /*inputsSorted=*/false);
  };
  VELOX_ASSERT_USER_THROW(
      windowOn({nullptr}, {key}), "CudfWindow partition keys must not be null");
  VELOX_ASSERT_USER_THROW(
      windowOn({}, {nullptr}), "CudfWindow sorting keys must not be null");
}

TEST_F(PhysicalPlanTest, outputTypes) {
  const auto source = upload();
  const auto key = bigintField("k");
  // A node that keeps the columns of its source takes its output type from
  // it.
  EXPECT_EQ(
      *std::make_shared<CudfEnforceSingleRowNode>("single-row", source)
           ->outputType(),
      *input_->rowType());
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfEnforceSingleRowNode>("single-row", nullptr),
      "CudfEnforceSingleRow must have a source");
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfBatchConcatNode>("concat", nullptr),
      "CudfBatchConcat must have a source");
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfFromVeloxNode>("upload", nullptr),
      "CudfFromVelox must have a source");
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfToVeloxNode>("download", nullptr),
      "CudfToVelox must have a source");

  // The nodes that add columns take the names of those columns and derive
  // their output type, as their core counterparts do.
  EXPECT_EQ(
      *std::make_shared<CudfAssignUniqueIdNode>(
           "unique-id", source, "id", /*taskUniqueId=*/1)
           ->outputType(),
      *ROW({"k", "id"}, BIGINT()));
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfAssignUniqueIdNode>(
          "unique-id", nullptr, "id", /*taskUniqueId=*/1),
      "CudfAssignUniqueId must have a source");

  EXPECT_EQ(
      *std::make_shared<CudfMarkDistinctNode>(
           "mark-distinct", source, "m", Keys{key})
           ->outputType(),
      *ROW({{"k", BIGINT()}, {"m", BOOLEAN()}}));
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfMarkDistinctNode>(
          "mark-distinct", nullptr, "m", Keys{key}),
      "CudfMarkDistinct must have a source");
  // The same rule as core::MarkDistinctNode has, and keys the operator can
  // find in its input.
  auto markDistinct = [&](Keys distinctKeys) {
    return std::make_shared<CudfMarkDistinctNode>(
        "mark-distinct", source, "m", std::move(distinctKeys));
  };
  VELOX_ASSERT_USER_THROW(
      markDistinct({}), "CudfMarkDistinct must specify distinct keys");
  VELOX_ASSERT_USER_THROW(
      markDistinct({nullptr}),
      "CudfMarkDistinct distinct keys must not be null");
  VELOX_ASSERT_USER_THROW(
      markDistinct({bigintField("x")}),
      "CudfMarkDistinct distinct key not found in the source: x");

  using GroupingSets = std::vector<std::vector<std::string>>;
  auto groupId = [&](core::PlanNodePtr groupIdSource,
                     GroupingSets groupingSets) {
    return std::make_shared<CudfGroupIdNode>(
        "group-id",
        std::move(groupIdSource),
        std::move(groupingSets),
        std::vector<core::GroupIdNode::GroupingKeyInfo>{{"g", key}},
        Keys{key},
        "gid");
  };
  const GroupingSets twoSets{{"g"}, {}};
  EXPECT_EQ(
      *groupId(source, twoSets)->outputType(),
      *ROW({"g", "k", "gid"}, BIGINT()));
  EXPECT_EQ(groupId(source, twoSets)->numGroupingKeys(), 1);
  VELOX_ASSERT_USER_THROW(
      groupId(nullptr, twoSets), "CudfGroupId must have a source");
  // The same rule as core::GroupIdNode has.
  VELOX_ASSERT_USER_THROW(
      groupId(source, {{"g"}}),
      "CudfGroupId must have two or more grouping sets");
  VELOX_ASSERT_USER_THROW(
      groupId(source, {}), "CudfGroupId must have two or more grouping sets");

  core::AggregationNode::Aggregate sum;
  sum.call = std::make_shared<core::CallTypedExpr>(
      BIGINT(), std::vector<core::TypedExprPtr>{key}, "sum");
  sum.rawInputTypes = {BIGINT()};
  auto aggregation = [&](core::PlanNodePtr aggregationSource,
                         std::vector<std::string> names) {
    return std::make_shared<CudfAggregationNode>(
        "aggregation",
        std::move(aggregationSource),
        core::AggregationNode::Step::kSingle,
        Keys{key},
        std::move(names),
        std::vector<core::AggregationNode::Aggregate>{sum},
        /*ignoreNullKeys=*/false);
  };
  EXPECT_EQ(
      *aggregation(source, {"s"})->outputType(), *ROW({"k", "s"}, BIGINT()));
  VELOX_ASSERT_USER_THROW(
      aggregation(source, {}),
      "Number of aggregate names and aggregates in CudfAggregation must be the same");
  VELOX_ASSERT_USER_THROW(
      aggregation(nullptr, {"s"}), "CudfAggregation must have a source");
}

TEST_F(PhysicalPlanTest, notSerializable) {
  const auto source = upload();
  VELOX_ASSERT_THROW(source->serialize(), "is not serializable");
  VELOX_ASSERT_THROW(
      std::make_shared<CudfOrderByNode>(
          "sort",
          source,
          Keys{bigintField("k")},
          Orders{core::kAscNullsLast},
          /*isPartial=*/false)
          ->serialize(),
      "cuDF plan node is not serializable: CudfOrderBy");
}

TEST_F(PhysicalPlanTest, rowNumberNode) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2, 1, 3}),
       makeFlatVector<int64_t>({10, 20, 30, 40})});
  auto source = std::make_shared<CudfFromVeloxNode>(
      "upload", PlanBuilder().values({data}).planNode());
  using Keys = std::vector<core::FieldAccessTypedExprPtr>;
  const Keys keys{std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0")};

  // The output type comes from the source and the row number column name.
  {
    auto rowNumber = std::make_shared<CudfRowNumberNode>(
        "row-number", source, keys, "rn", std::nullopt);
    EXPECT_TRUE(rowNumber->generateRowNumber());
    EXPECT_EQ(*rowNumber->outputType(), *ROW({"c0", "c1", "rn"}, BIGINT()));
    EXPECT_NE(
        rowNumber->toString(/*detailed=*/true).find("partition by (c0)"),
        std::string::npos);
    AssertQueryBuilder(std::make_shared<CudfToVeloxNode>("download", rowNumber))
        .assertResults(makeRowVector(
            {"c0", "c1", "rn"},
            {makeFlatVector<int64_t>({1, 2, 1, 3}),
             makeFlatVector<int64_t>({10, 20, 30, 40}),
             makeFlatVector<int64_t>({1, 1, 2, 1})}));
  }

  // A limit without a row number column keeps the columns of the source.
  {
    auto rowNumber = std::make_shared<CudfRowNumberNode>(
        "row-number", source, keys, std::nullopt, 1);
    EXPECT_FALSE(rowNumber->generateRowNumber());
    EXPECT_EQ(*rowNumber->outputType(), *data->rowType());
    AssertQueryBuilder(std::make_shared<CudfToVeloxNode>("download", rowNumber))
        .assertResults(makeRowVector(
            {"c0", "c1"},
            {makeFlatVector<int64_t>({1, 2, 3}),
             makeFlatVector<int64_t>({10, 20, 40})}));
  }

  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfRowNumberNode>(
          "row-number", nullptr, keys, "rn", std::nullopt),
      "CudfRowNumber must have a source");
  VELOX_ASSERT_USER_THROW(
      std::make_shared<CudfRowNumberNode>(
          "row-number", source, Keys{nullptr}, "rn", std::nullopt),
      "CudfRowNumber keys must not be null");
}

TEST_F(PhysicalPlanTest, topNRowNumberNode) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2, 1, 3}),
       makeFlatVector<int64_t>({10, 20, 30, 40})});
  auto source = std::make_shared<CudfFromVeloxNode>(
      "upload", PlanBuilder().values({data}).planNode());
  auto topN = std::make_shared<CudfTopNRowNumberNode>(
      "top-n",
      source,
      core::TopNRowNumberNode::RankFunction::kRowNumber,
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0")},
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c1")},
      std::vector<core::SortOrder>{core::SortOrder(true, false)},
      /*limit=*/1,
      /*rowNumberColumnName=*/std::nullopt);
  AssertQueryBuilder(std::make_shared<CudfToVeloxNode>("download", topN))
      .assertResults(makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<int64_t>({1, 2, 3}),
           makeFlatVector<int64_t>({10, 20, 40})}));
}

TEST_F(PhysicalPlanTest, maxDrivers) {
  // Returns the driver count of the pipeline that runs 'operatorType'.
  auto numDrivers = [](const exec::Task& task, std::string_view operatorType) {
    for (const auto& pipeline : task.taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        if (op.operatorType == operatorType) {
          return op.numDrivers;
        }
      }
    }
    VELOX_FAIL("No {} operator", operatorType);
  };
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  // A pipeline with cuDF nodes feeds a CPU-only pipeline.
  auto upload = std::make_shared<CudfFromVeloxNode>(
      "upload", PlanBuilder(ids).values({input_}, true).planNode());
  auto download = std::make_shared<CudfToVeloxNode>("download", upload);
  auto plan = PlanBuilder(download, ids)
                  .localPartitionRoundRobin()
                  .project({"k + 1 AS k"})
                  .planNode();
  // A final sort must stay single-threaded under any limit.
  auto sort = std::make_shared<CudfToVeloxNode>(
      "sort-download",
      std::make_shared<CudfOrderByNode>(
          "sort",
          std::make_shared<CudfFromVeloxNode>(
              "sort-upload", PlanBuilder().values({input_}, true).planNode()),
          std::vector<core::FieldAccessTypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "k")},
          std::vector<core::SortOrder>{core::kAscNullsLast},
          /*isPartial=*/false));

  for (const auto maxDrivers :
       std::vector<std::optional<int32_t>>{std::nullopt, 2}) {
    SCOPED_TRACE(maxDrivers.value_or(0));
    CudfConfig::getInstance().maxDrivers = maxDrivers;
    std::shared_ptr<exec::Task> task;
    AssertQueryBuilder(plan).queryCtx(queryCtx_).maxDrivers(8).copyResults(
        pool(), task);
    EXPECT_EQ(numDrivers(*task, "CudfFromVelox"), maxDrivers.value_or(8));
    EXPECT_EQ(numDrivers(*task, "FilterProject"), 8);

    task = AssertQueryBuilder(sort)
               .queryCtx(queryCtx_)
               .maxDrivers(8)
               .assertResults(
                   makeRowVector({"k"}, {makeFlatVector<int64_t>({1, 2, 3})}));
    EXPECT_EQ(numDrivers(*task, "CudfOrderBy"), 1);
  }
}

TEST_F(PhysicalPlanTest, descriptorDeviceNode) {
  auto original = app(values(), Kind::kCudf, Kind::kCudf);
  auto cudfPlan = rewrite(original);
  EXPECT_EQ(count(cudfPlan, "CudfFromVelox"), 1);
  EXPECT_EQ(count(cudfPlan, "CudfToVelox"), 1);
  EXPECT_EQ(original->sources()[0]->name(), "Values");
  check(cudfPlan, input_);
  EXPECT_EQ(rewrite(cudfPlan), cudfPlan);
}

TEST_F(PhysicalPlanTest, intrinsicDeviceNode) {
  auto node = std::make_shared<NativeGpuNode>("native", values());
  auto cudfPlan = rewrite(node);
  check(cudfPlan, input_);
  EXPECT_EQ(count(cudfPlan, "CudfFromVelox"), 1);
  EXPECT_EQ(count(cudfPlan, "CudfToVelox"), 1);
}

TEST_F(PhysicalPlanTest, descriptorHostNode) {
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto source =
      PlanBuilder(ids).values({input_}).project({"k + 1 AS k"}).planNode();
  auto middle = app(source, Kind::kVelox, Kind::kVelox);
  auto plan = PlanBuilder(middle, ids).orderBy({"k"}, false).planNode();
  auto cudfPlan = rewrite(plan);
  EXPECT_EQ(count(cudfPlan, "CudfFromVelox"), 2);
  EXPECT_EQ(count(cudfPlan, "CudfToVelox"), 2);
  EXPECT_EQ(count(cudfPlan, "CudfFilterProject"), 1);
  EXPECT_EQ(count(cudfPlan, "CudfOrderBy"), 1);
  check(cudfPlan, makeRowVector({"k"}, {makeFlatVector<int64_t>({2, 3, 4})}));
}

TEST_F(PhysicalPlanTest, perSourceContracts) {
  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  auto left = PlanBuilder(ids).values({input_}).project({"k"}).planNode();
  auto right = PlanBuilder(ids).values({input_}).planNode();
  auto node = std::make_shared<AppNode>(
      "multi",
      std::vector<core::PlanNodePtr>{left, right},
      input_->rowType(),
      CudfPlanNodeTraits{{Kind::kCudf, Kind::kVelox}, Kind::kCudf});
  auto cudfPlan = rewrite(node, Kind::kCudf);
  EXPECT_EQ(cudfPlan->sources()[0]->name(), "CudfFilterProject");
  EXPECT_EQ(cudfPlan->sources()[1], right);
  validateCudfPlan(cudfPlan, *queryCtx_, Kind::kCudf);
}

TEST_F(PhysicalPlanTest, sourceAndSinkContracts) {
  auto source = std::make_shared<AppNode>(
      "gpu-source",
      std::vector<core::PlanNodePtr>{},
      input_->rowType(),
      CudfPlanNodeTraits{{}, Kind::kCudf});
  EXPECT_EQ(rewrite(source)->name(), "CudfToVelox");
  EXPECT_EQ(rewrite(source, Kind::kCudf), source);
  auto sink = std::make_shared<AppNode>(
      "sink",
      std::vector<core::PlanNodePtr>{values()},
      input_->rowType(),
      CudfPlanNodeTraits{{Kind::kCudf}, {}});
  auto cudfPlan = rewrite(sink);
  EXPECT_EQ(cudfPlan->name(), "AppForward");
  EXPECT_EQ(cudfPlan->sources()[0]->name(), "CudfFromVelox");
  EXPECT_EQ(count(cudfPlan, "CudfToVelox"), 0);
}

TEST_F(PhysicalPlanTest, rebuilderKeepsSources) {
  unregisterCudfPlanNodeDescriptor("app-test");
  registerCudfPlanNodeDescriptor(
      "app-test", std::make_shared<AppDescriptor>(true));
  VELOX_ASSERT_THROW(
      rewrite(app(values(), Kind::kCudf, Kind::kCudf)),
      "must install the rewritten sources");
}

TEST_F(PhysicalPlanTest, rebuilderKeepsSchema) {
  unregisterCudfPlanNodeDescriptor("app-test");
  registerCudfPlanNodeDescriptor(
      "app-test", std::make_shared<AppDescriptor>(false, true));
  VELOX_ASSERT_THROW(
      rewrite(app(values(), Kind::kCudf, Kind::kCudf)),
      "must preserve its output schema");
}

TEST_F(PhysicalPlanTest, rebuilderKeepsId) {
  unregisterCudfPlanNodeDescriptor("app-test");
  registerCudfPlanNodeDescriptor(
      "app-test", std::make_shared<AppDescriptor>(false, false, true));
  VELOX_ASSERT_USER_THROW(
      rewrite(app(values(), Kind::kCudf, Kind::kCudf)),
      "Rebuilding a plan node must preserve its ID: AppForward");
}

TEST_F(PhysicalPlanTest, explicitContext) {
  auto invalid = std::make_shared<NativeGpuNode>("native", values());
  CudfPlanRewriter::Config missingContext;
  VELOX_ASSERT_THROW(
      CudfPlanRewriter::rewrite(values(), missingContext),
      "requires the task's QueryCtx");
  auto valid = rewrite(invalid, Kind::kCudf);
  VELOX_ASSERT_THROW(
      validateCudfPlan(valid, *queryCtx_), "requested task representation");
}

TEST_F(PhysicalPlanTest, sharedQueryContext) {
  auto plan = PlanBuilder().values({input_}).project({"k + 1 AS k"}).planNode();
  std::vector<std::future<core::PlanNodePtr>> fragments;
  for (size_t i = 0; i < 8; ++i) {
    fragments.push_back(std::async(std::launch::async, [&, plan] {
      core::PlanNodePtr result;
      for (size_t repeat = 0; repeat < 20; ++repeat) {
        result = rewrite(plan);
      }
      return result;
    }));
  }
  for (auto& fragment : fragments) {
    EXPECT_EQ(count(fragment.get(), "CudfFilterProject"), 1);
  }
}

TEST_F(PhysicalPlanTest, descriptorRegistration) {
  VELOX_ASSERT_USER_THROW(
      registerCudfPlanNodeDescriptor(
          "app-test", std::make_shared<AppDescriptor>()),
      "cuDF plan descriptor already registered: app-test");
  VELOX_ASSERT_USER_THROW(
      registerCudfPlanNodeDescriptor("null-descriptor", nullptr),
      "cuDF plan descriptor must not be null: null-descriptor");
}

// The rewriter and validateCudfPlan() reject the same broken plans.
TEST_F(PhysicalPlanTest, brokenPlans) {
  auto appNode = [&](const core::PlanNodeId& id,
                     std::vector<core::PlanNodePtr> sources,
                     CudfPlanNodeTraits traits) {
    return std::make_shared<AppNode>(
        id, std::move(sources), input_->rowType(), std::move(traits));
  };
  auto expectRejected = [&](const core::PlanNodePtr& plan,
                            const std::string& message) {
    SCOPED_TRACE(message);
    VELOX_ASSERT_USER_THROW(validateCudfPlan(plan, *queryCtx_), message);
    VELOX_ASSERT_USER_THROW(rewrite(plan), message);
  };

  expectRejected(
      std::make_shared<CudfToVeloxNode>(
          "same", std::make_shared<CudfFromVeloxNode>("same", values())),
      "Duplicate plan node ID: same");

  // A node with no output cannot be the source of another node.
  auto sink = appNode("sink", {values()}, {{Kind::kVelox}, {}});
  expectRejected(
      appNode("consumer", {sink}, {{Kind::kVelox}, Kind::kVelox}),
      "A terminal sink cannot feed another node");

  expectRejected(
      appNode("no-inputs", {values()}, {{}, Kind::kVelox}),
      "Incorrect input contract for AppForward (no-inputs)");

  // The contract of a core class is checked against a subclass as well.
  expectRejected(
      std::make_shared<ExchangeWithSourceNode>(
          "exchange-with-source",
          core::ShuffleOptions{
              .transportKind = std::string{core::TransportKind::kUcx}},
          values()),
      "Incorrect input contract for Exchange (exchange-with-source)");
}

// A fixed point runs its nested plans as subtasks. They are not sources of
// the node, so validation cannot check them and fails a plan that has one.
TEST_F(PhysicalPlanTest, fixedPoint) {
  const auto schema = ROW("x", BIGINT());
  // The body hands the host vectors of the state to a node that takes cuDF
  // vectors.
  const auto body = std::make_shared<CudfToVeloxNode>(
      "download",
      std::make_shared<core::StateSourceNode>(
          "state_source", "n", schema->names(), /*delta=*/false, schema));
  const auto fixedPoint = std::make_shared<core::FixedPointNode>(
      "fixed_point",
      std::vector<core::StateDeclarationPtr>{
          std::make_shared<core::VectorStateDeclaration>(
              "n", schema, /*initialPlan=*/nullptr, /*append=*/false)},
      std::vector<core::PlanNodePtr>{body},
      core::ConvergenceConfig{
          .maxIterations = 1, .errorWhenMaxIterationReached = false},
      "n");
  VELOX_ASSERT_USER_THROW(
      validateCudfPlan(fixedPoint, *queryCtx_),
      "FixedPoint is not supported in a cuDF plan: fixed_point");
  VELOX_ASSERT_USER_THROW(
      validateCudfPlan(
          PlanBuilder()
              .addNode([&](auto, auto) { return fixedPoint; })
              .project({"x + 1"})
              .planNode(),
          *queryCtx_),
      "FixedPoint is not supported in a cuDF plan: fixed_point");
}

TEST_F(PhysicalPlanTest, unsupportedColumns) {
  auto maps =
      makeMapVector<int64_t, int64_t>({{{1, 10}}, {{2, 20}}, {{3, 30}}});
  auto data =
      makeRowVector({"k", "m"}, {makeFlatVector<int64_t>({3, 1, 2}), maps});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"k"})
                  .orderBy({"k"}, false)
                  .planNode();
  auto cudfPlan = rewrite(plan);
  auto sort = core::PlanNode::findFirstNode<CudfOrderByNode>(cudfPlan.get());
  ASSERT_NE(sort, nullptr);
  ASSERT_TRUE(sort->sources()[0]->is<CudfFromVeloxNode>());
  EXPECT_TRUE(sort->sources()[0]->sources()[0]->is<core::ProjectNode>());
  EXPECT_EQ(count(cudfPlan, "CudfFromVelox"), 1);
  check(cudfPlan, input_);
}

TEST_F(PhysicalPlanTest, cudfDisabled) {
  queryCtx_ = core::QueryCtx::create(
      executor_.get(),
      core::QueryConfig({{CudfConfig::kCudfEnabled, "false"}}));
  auto plan = PlanBuilder().values({input_}).project({"k + 1 AS k"}).planNode();
  EXPECT_EQ(rewrite(plan), plan);
  check(plan, makeRowVector({"k"}, {makeFlatVector<int64_t>({4, 2, 3})}));
}

TEST_F(PhysicalPlanTest, noCpuFallback) {
  auto strictRewrite = [&](const core::PlanNodePtr& plan) {
    return rewrite(plan, Kind::kVelox, /*allowCpuFallback=*/false);
  };
  auto unsupported = PlanBuilder()
                         .values({input_})
                         .expand({{"k", "0 AS gid"}, {"k", "1"}})
                         .planNode();
  EXPECT_TRUE(rewrite(unsupported)->is<core::ExpandNode>());
  VELOX_ASSERT_USER_THROW(
      strictRewrite(unsupported),
      "CPU fallback is disabled for unsupported plan node: Expand (1)");

  // The query config is not consulted.
  queryCtx_ = core::QueryCtx::create(
      executor_.get(),
      core::QueryConfig({{CudfConfig::kCudfAllowCpuFallback, "false"}}));
  EXPECT_TRUE(rewrite(unsupported)->is<core::ExpandNode>());

  auto partition = PlanBuilder().values({input_}).localPartition({}).planNode();
  auto scaled = core::LocalPartitionNode::Builder(
                    *partition->as<core::LocalPartitionNode>())
                    .scaleWriter(true)
                    .build();
  VELOX_ASSERT_USER_THROW(
      strictRewrite(scaled),
      "CPU fallback is disabled for unsupported plan node: LocalPartition (1)");

  // A leaf is checked too. Values is the one leaf that may stay on the CPU.
  {
    auto exchange = std::make_shared<core::ExchangeNode>(
        "exchange",
        ROW("k", BIGINT()),
        core::ShuffleOptions{
            .transportKind = std::string{core::TransportKind::kInMemory}});
    EXPECT_EQ(rewrite(exchange), exchange);
    VELOX_ASSERT_USER_THROW(
        strictRewrite(exchange),
        "CPU fallback is disabled for unsupported plan node: Exchange (exchange): Exchange transport is not UCX: in-memory");
  }
  {
    auto mergeExchange = std::make_shared<core::MergeExchangeNode>(
        "merge",
        ROW("k", BIGINT()),
        std::vector<core::FieldAccessTypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "k")},
        std::vector<core::SortOrder>{core::kAscNullsLast},
        core::ShuffleOptions{
            .transportKind = std::string{core::TransportKind::kInMemory}});
    EXPECT_EQ(rewrite(mergeExchange), mergeExchange);
    VELOX_ASSERT_USER_THROW(
        strictRewrite(mergeExchange),
        "CPU fallback is disabled for unsupported plan node: MergeExchange (merge): Exchange transport is not UCX: in-memory");
  }
  {
    auto arrowStream = std::make_shared<core::ArrowStreamNode>(
        "arrow", ROW("k", BIGINT()), std::make_shared<ArrowArrayStream>());
    EXPECT_EQ(rewrite(arrowStream), arrowStream);
    VELOX_ASSERT_USER_THROW(
        strictRewrite(arrowStream),
        "CPU fallback is disabled for unsupported plan node: ArrowStream (arrow): ArrowStream has no cuDF plan node");
  }
  {
    auto plan = values();
    EXPECT_EQ(strictRewrite(plan), plan);
  }
  {
    auto scan = PlanBuilder().tableScan(ROW("k", BIGINT())).planNode();
    EXPECT_EQ(rewrite(scan), scan);
    VELOX_ASSERT_USER_THROW(
        strictRewrite(scan),
        "CPU fallback is disabled for unsupported plan node: TableScan (0): TableScan is not read on the GPU: Connector is not CudfHiveConnector or CudfIcebergConnector: test-hive");
  }
}

TEST_F(PhysicalPlanTest, outputTransport) {
  for (auto transport :
       {core::TransportKind::kInMemory, core::TransportKind::kUcx}) {
    auto plan =
        PlanBuilder()
            .values({input_})
            .partialAggregation({}, {"sum(k)"})
            .partitionedOutput(
                {},
                1,
                false,
                {},
                core::ShuffleOptions{.transportKind = std::string{transport}})
            .planNode();
    auto cudfPlan = rewrite(plan);
    EXPECT_TRUE(cudfPlan->is<core::PartitionedOutputNode>());
    EXPECT_EQ(
        cudfPlan->sources()[0]->name(),
        transport == core::TransportKind::kUcx ? "CudfAggregation"
                                               : "CudfToVelox");
    auto aggregation =
        core::PlanNode::findFirstNode<CudfAggregationNode>(cudfPlan.get());
    ASSERT_NE(aggregation, nullptr);
  }
}

TEST_F(PhysicalPlanTest, inputTransport) {
  const auto inputType = ROW("s", BIGINT());
  for (auto transport :
       {core::TransportKind::kInMemory, core::TransportKind::kUcx}) {
    auto plan =
        PlanBuilder()
            .exchange(
                inputType,
                core::ShuffleOptions{.transportKind = std::string{transport}})
            .finalAggregation({}, {"sum(s)"}, {{BIGINT()}})
            .planNode();
    auto cudfPlan = rewrite(plan);
    auto aggregation =
        core::PlanNode::findFirstNode<CudfAggregationNode>(cudfPlan.get());
    ASSERT_NE(aggregation, nullptr);
    EXPECT_EQ(
        aggregation->sources()[0]->name(),
        transport == core::TransportKind::kUcx ? "Exchange" : "CudfFromVelox");
  }
}

TEST_F(PhysicalPlanTest, ucxMerge) {
  auto type = ROW("s", BIGINT());
  auto merge = std::make_shared<core::MergeExchangeNode>(
      "merge",
      type,
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "s")},
      std::vector<core::SortOrder>{core::SortOrder(true, false)},
      core::ShuffleOptions{
          .transportKind = std::string{core::TransportKind::kUcx}});
  auto cudfPlan = rewrite(merge, Kind::kCudf);
  EXPECT_EQ(count(cudfPlan, "CudfOrderBy"), 1);
  EXPECT_EQ(cudfPlan->sources()[0]->id(), merge->id());
}
} // namespace
} // namespace facebook::velox::cudf_velox::test
