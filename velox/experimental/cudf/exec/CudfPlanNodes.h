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
#pragma once

#include "velox/experimental/cudf/exec/CudfPlanNode.h"

namespace facebook::velox::cudf_velox {

/// Base class of cuDF plan nodes with one source that take and produce cuDF
/// vectors.
class CudfUnaryPlanNode : public CudfPlanNode {
 public:
  CudfPlanNodeTraits cudfTraits() const override {
    return {{InputRepresentation::kCudf}, VectorRepresentation::kCudf, {}};
  }

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

 protected:
  CudfUnaryPlanNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      RowTypePtr outputType)
      : CudfPlanNode(id),
        sources_{std::move(source)},
        outputType_(std::move(outputType)) {}

  template <typename Node>
  core::PlanNodePtr copyWithSources(
      std::vector<core::PlanNodePtr> sources) const {
    VELOX_CHECK_EQ(sources.size(), 1);
    VELOX_USER_CHECK_NOT_NULL(sources[0], "{} must have a source", name());
    // The node was checked against the type of its source, and a node that
    // keeps the columns of its source took its output type from it.
    VELOX_USER_CHECK(
        *sources[0]->outputType() == *sources_[0]->outputType(),
        "{} must keep the type of its source: {}, new source has {}",
        name(),
        sources_[0]->outputType()->toString(),
        sources[0]->outputType()->toString());
    auto copy = std::make_shared<Node>(static_cast<const Node&>(*this));
    copy->sources_ = std::move(sources);
    return copy;
  }

  std::vector<core::PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

/// One physical cuDF node for the Filter, Project, or fused Filter+Project
/// execution unit.
class CudfFilterProjectNode : public CudfUnaryPlanNode {
 public:
  /// 'filter' and 'filterNodeId' are set together, for a node that filters,
  /// and 'filter' is a BOOLEAN expression.
  /// 'projectNodeId' is set for a node that projects: 'projections' then has
  /// one expression of the matching type for each column of 'outputType'.
  /// Without it, 'projections' is empty and 'outputType' is the type of
  /// 'source'. 'lazyDereference' is allowed only for a projection without a
  /// filter. Throws if the arguments break these rules, or if
  /// unsupportedReason() has a reason for the node.
  CudfFilterProjectNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      RowTypePtr outputType,
      std::optional<core::PlanNodeId> filterNodeId,
      std::optional<core::PlanNodeId> projectNodeId,
      core::TypedExprPtr filter,
      std::vector<core::TypedExprPtr> projections,
      bool lazyDereference);

  /// Returns why cuDF cannot run 'filter' followed by 'projections' over an
  /// input of 'inputType', whatever the session, or std::nullopt. 'filter' is
  /// null when there is no filter.
  static std::optional<std::string> unsupportedReason(
      const RowTypePtr& inputType,
      const core::TypedExprPtr& filter,
      const std::vector<core::TypedExprPtr>& projections);

  /// Whether cuDF can evaluate the filter and the projections.
  std::optional<std::string> unsupportedReasonForSession(
      const core::QueryCtx& queryCtx) const override;

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfFilterProjectNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfFilterProject";
  }

  bool hasFilter() const {
    return filter_ != nullptr;
  }

  bool hasProject() const {
    return projectNodeId_.has_value();
  }

  const std::optional<core::PlanNodeId>& filterNodeId() const {
    return filterNodeId_;
  }

  const std::optional<core::PlanNodeId>& projectNodeId() const {
    return projectNodeId_;
  }

  const core::TypedExprPtr& filter() const {
    return filter_;
  }

  const std::vector<core::TypedExprPtr>& projections() const {
    return projections_;
  }

  bool isLazyDereference() const {
    return lazyDereference_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::optional<core::PlanNodeId> filterNodeId_;
  const std::optional<core::PlanNodeId> projectNodeId_;
  const core::TypedExprPtr filter_;
  const std::vector<core::TypedExprPtr> projections_;
  const bool lazyDereference_;
};

/// Aggregates with cuDF. The state of each aggregate, which a partial step
/// produces and a final or intermediate step reads, has the type that the
/// aggregate function declares for its raw input types.
class CudfAggregationNode : public CudfUnaryPlanNode {
 public:
  /// The output has the grouping keys followed by one column for each
  /// aggregate, named by 'aggregateNames', with the type of its call.
  CudfAggregationNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      core::AggregationNode::Step step,
      std::vector<core::FieldAccessTypedExprPtr> groupingKeys,
      const std::vector<std::string>& aggregateNames,
      std::vector<core::AggregationNode::Aggregate> aggregates,
      bool ignoreNullKeys);

  /// Whether cuDF implements the aggregates for this step and can evaluate
  /// their inputs and the grouping keys.
  std::optional<std::string> unsupportedReasonForSession(
      const core::QueryCtx& queryCtx) const override;

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfAggregationNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfAggregation";
  }

  core::AggregationNode::Step step() const {
    return step_;
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const std::vector<core::FieldAccessTypedExprPtr>& groupingKeys() const {
    return groupingKeys_;
  }

  const std::vector<core::AggregationNode::Aggregate>& aggregates() const {
    return aggregates_;
  }

  bool ignoreNullKeys() const {
    return ignoreNullKeys_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const core::AggregationNode::Step step_;
  const std::vector<core::FieldAccessTypedExprPtr> groupingKeys_;
  const std::vector<core::AggregationNode::Aggregate> aggregates_;
  const bool ignoreNullKeys_;
};

/// Hash join that runs on cuDF. The first source is the probe side and the
/// second is the build side. NULL join keys never match each other.
class CudfHashJoinNode : public CudfPlanNode {
 public:
  /// Returns why cuDF does not implement a hash join of 'joinType' with this
  /// null awareness and filter presence, or std::nullopt if it does. cuDF
  /// implements inner, left, right, full, left semi filter, right semi filter,
  /// left semi project and anti joins, except a null-aware anti join with a
  /// filter.
  static std::optional<std::string>
  unsupportedReason(core::JoinType joinType, bool nullAware, bool hasFilter);

  /// 'leftKeys' are columns of 'probeSource' and 'rightKeys' are columns of
  /// 'buildSource': at least one on each side, as many on each side, with
  /// matching types. Each column of 'outputType' is a column of exactly one
  /// source, of a side that 'joinType' keeps, and a semi project join appends
  /// a BOOLEAN match column. Throws if they are not, or if unsupportedReason()
  /// has a reason for the join.
  CudfHashJoinNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr probeSource,
      core::PlanNodePtr buildSource,
      RowTypePtr outputType,
      core::JoinType joinType,
      bool nullAware,
      std::vector<core::FieldAccessTypedExprPtr> leftKeys,
      std::vector<core::FieldAccessTypedExprPtr> rightKeys,
      core::TypedExprPtr filter);

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

  CudfPlanNodeTraits cudfTraits() const override {
    return {
        {InputRepresentation::kCudf, InputRepresentation::kCudf},
        VectorRepresentation::kCudf,
        {}};
  }

  /// Whether cuDF can evaluate the join filter, and as a cuDF AST if
  /// filterRequiresAst().
  std::optional<std::string> unsupportedReasonForSession(
      const core::QueryCtx& queryCtx) const override;

  /// True for the join types whose filter CudfHashJoinProbe applies only as a
  /// cuDF AST over both sides: full, semi and anti joins. The other join types
  /// can also evaluate the filter over the joined rows.
  bool filterRequiresAst() const;

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override;

  std::string_view name() const override {
    return "CudfHashJoin";
  }

  core::JoinType joinType() const {
    return joinType_;
  }

  bool isNullAware() const {
    return nullAware_;
  }

  bool isInnerJoin() const {
    return core::isInnerJoin(joinType_);
  }

  bool isLeftJoin() const {
    return core::isLeftJoin(joinType_);
  }

  bool isRightJoin() const {
    return core::isRightJoin(joinType_);
  }

  bool isFullJoin() const {
    return core::isFullJoin(joinType_);
  }

  bool isLeftSemiFilterJoin() const {
    return core::isLeftSemiFilterJoin(joinType_);
  }

  bool isLeftSemiProjectJoin() const {
    return core::isLeftSemiProjectJoin(joinType_);
  }

  bool isRightSemiFilterJoin() const {
    return core::isRightSemiFilterJoin(joinType_);
  }

  bool isAntiJoin() const {
    return core::isAntiJoin(joinType_);
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const std::vector<core::FieldAccessTypedExprPtr>& leftKeys() const {
    return leftKeys_;
  }

  const std::vector<core::FieldAccessTypedExprPtr>& rightKeys() const {
    return rightKeys_;
  }

  const core::TypedExprPtr& filter() const {
    return filter_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const core::JoinType joinType_;
  const bool nullAware_;
  const std::vector<core::FieldAccessTypedExprPtr> leftKeys_;
  const std::vector<core::FieldAccessTypedExprPtr> rightKeys_;
  const core::TypedExprPtr filter_;
  std::vector<core::PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

/// Nested loop join that runs on cuDF. The first source is the probe side
/// and the second is the build side.
class CudfNestedLoopJoinNode : public CudfPlanNode {
 public:
  /// Returns why cuDF does not implement a nested loop join of 'joinType'
  /// with this output, or std::nullopt if it does. cuDF implements inner,
  /// left, right, full and left semi project joins. A left semi project join
  /// outputs no column of 'buildType'.
  static std::optional<std::string> unsupportedReason(
      core::JoinType joinType,
      const RowTypePtr& buildType,
      const RowTypePtr& outputType);

  /// Each column of 'outputType' is a column of exactly one source, and a
  /// left semi project join appends a BOOLEAN match column. Throws if they
  /// are not, or if unsupportedReason() has a reason for the join.
  CudfNestedLoopJoinNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr probeSource,
      core::PlanNodePtr buildSource,
      RowTypePtr outputType,
      core::JoinType joinType,
      core::TypedExprPtr joinCondition);

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

  CudfPlanNodeTraits cudfTraits() const override {
    return {
        {InputRepresentation::kCudf, InputRepresentation::kCudf},
        VectorRepresentation::kCudf,
        {}};
  }

  /// Whether cuDF can evaluate the join condition.
  std::optional<std::string> unsupportedReasonForSession(
      const core::QueryCtx& queryCtx) const override;

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override;

  std::string_view name() const override {
    return "CudfNestedLoopJoin";
  }

  core::JoinType joinType() const {
    return joinType_;
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const core::TypedExprPtr& joinCondition() const {
    return joinCondition_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const core::JoinType joinType_;
  const core::TypedExprPtr joinCondition_;
  std::vector<core::PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

/// Sorts with cuDF. A final sort runs in one driver and produces the whole
/// input in order. A partial sort runs in every driver of its pipeline, and
/// each driver produces only its own input in order, so the plan needs a
/// CudfLocalMergeNode downstream to produce one ordered stream.
class CudfOrderByNode : public CudfUnaryPlanNode {
 public:
  /// Throws if there is no sorting key, a sorting key is null or repeated, or
  /// the number of sorting orders differs from the number of sorting keys.
  CudfOrderByNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
      std::vector<core::SortOrder> sortingOrders,
      bool isPartial);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfOrderByNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfOrderBy";
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<core::SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  bool isPartial() const {
    return isPartial_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<core::SortOrder> sortingOrders_;
  const bool isPartial_;
};

/// Keeps the first 'count' rows in sorting order. A final node runs in one
/// driver. A partial node keeps 'count' rows per driver, so the plan needs a
/// final CudfTopNNode downstream.
class CudfTopNNode : public CudfUnaryPlanNode {
 public:
  /// Throws for the sorting keys and orders CudfOrderByNode rejects, and if
  /// 'count' is not positive.
  CudfTopNNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
      std::vector<core::SortOrder> sortingOrders,
      int64_t count,
      bool isPartial);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfTopNNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfTopN";
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<core::SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  int64_t count() const {
    return count_;
  }

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  bool isPartial() const {
    return isPartial_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<core::SortOrder> sortingOrders_;
  const int64_t count_;
  const bool isPartial_;
};

/// Keeps the first 'limit' rows of each partition by row_number, rank or
/// dense_rank over the sorting keys.
class CudfTopNRowNumberNode : public CudfUnaryPlanNode {
 public:
  /// Returns why cuDF cannot rank with 'rankFunction' over these keys, or
  /// std::nullopt if it can. row_number takes any keys. rank and dense_rank
  /// compare the keys for equality, so they take no key with custom
  /// comparison and no ARRAY or MAP sorting key.
  static std::optional<std::string> unsupportedReason(
      core::TopNRowNumberNode::RankFunction rankFunction,
      const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys,
      const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys);

  /// Throws if unsupportedReason() has a reason for the ranking, 'limit' is
  /// not positive, there is no sorting key, or the number of sorting orders
  /// differs from the number of sorting keys. The output has the columns of
  /// 'source', followed by a BIGINT column named 'rowNumberColumnName' if
  /// that is set.
  CudfTopNRowNumberNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      core::TopNRowNumberNode::RankFunction rankFunction,
      std::vector<core::FieldAccessTypedExprPtr> partitionKeys,
      std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
      std::vector<core::SortOrder> sortingOrders,
      int32_t limit,
      const std::optional<std::string>& rowNumberColumnName);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfTopNRowNumberNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfTopNRowNumber";
  }

  core::TopNRowNumberNode::RankFunction rankFunction() const {
    return rankFunction_;
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<core::SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  int32_t limit() const {
    return limit_;
  }

  bool generateRowNumber() const {
    return generateRowNumber_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const core::TopNRowNumberNode::RankFunction rankFunction_;
  const std::vector<core::FieldAccessTypedExprPtr> partitionKeys_;
  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<core::SortOrder> sortingOrders_;
  const int32_t limit_;
  const bool generateRowNumber_;
};

/// Numbers the rows of each partition in input order and, with a limit, keeps
/// only the first 'limit' rows of each partition.
class CudfRowNumberNode : public CudfUnaryPlanNode {
 public:
  /// Takes the output type from 'source': its columns, followed by a BIGINT
  /// column named 'rowNumberColumnName' if that is set. Throws if 'source'
  /// or a partition key is null.
  ///
  /// @param partitionKeys Columns of 'source'. May be empty, which numbers
  /// all rows as one partition.
  /// @param limit Largest row number to keep in each partition, if set.
  CudfRowNumberNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      std::vector<core::FieldAccessTypedExprPtr> partitionKeys,
      const std::optional<std::string>& rowNumberColumnName,
      std::optional<int32_t> limit);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfRowNumberNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfRowNumber";
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  std::optional<int32_t> limit() const {
    return limit_;
  }

  /// Returns true if the output has a row number column after the columns of
  /// the source.
  bool generateRowNumber() const {
    return outputType()->size() > sources()[0]->outputType()->size();
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<core::FieldAccessTypedExprPtr> partitionKeys_;
  const std::optional<int32_t> limit_;
};

/// The core base preserves LocalPlanner's source pipelines and Task queues.
/// A boundary-only adapter supplies CudfLocalMerge until core has a factory
/// hook. Final: LocalPlanner matches the core base class before it asks a
/// translator, so a subclass could not get an operator of its own.
class CudfLocalMergeNode final : public core::LocalMergeNode {
 public:
  /// Throws if there is no source, if 'outputType' is not the type of the
  /// sources, or if there is not one sorting order for each sorting key.
  CudfLocalMergeNode(
      const core::PlanNodeId& id,
      std::vector<core::PlanNodePtr> sources,
      RowTypePtr outputType,
      std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
      std::vector<core::SortOrder> sortingOrders);

  std::string_view name() const override {
    return "CudfLocalMerge";
  }

  /// Throws, like CudfPlanNode::serialize(). The core base class would write
  /// its fields under a name that has no deserializer.
  folly::dynamic serialize() const override {
    VELOX_UNSUPPORTED("CudfLocalMerge plan node is not serializable");
  }

  /// Returns the same merge over 'sources', with the same ID and sorting
  /// keys. Throws unless each source has the type of the source it replaces.
  core::PlanNodePtr withSources(std::vector<core::PlanNodePtr> sources) const;
};

/// Explicit device-vector local exchange. Retaining the core base lets Task
/// provision the existing queues; only producer construction is adapted.
/// Final for the same reason as CudfLocalMergeNode.
class CudfLocalPartitionNode final : public core::LocalPartitionNode {
 public:
  /// Returns why cuDF cannot partition like 'node', or std::nullopt if it can.
  /// cuDF partitions by hash, round robin, round robin by row and gather, and
  /// does not scale writers.
  static std::optional<std::string> unsupportedReason(
      const core::LocalPartitionNode& node);

  /// Throws if unsupportedReason() has a reason for the partition function.
  CudfLocalPartitionNode(
      const core::PlanNodeId& id,
      Type type,
      core::PartitionFunctionSpecPtr partitionFunctionSpec,
      std::vector<core::PlanNodePtr> sources)
      : LocalPartitionNode(
            id,
            type,
            false,
            std::move(partitionFunctionSpec),
            std::move(sources)) {
    checkSupported();
  }

  std::string_view name() const override {
    return "CudfLocalPartition";
  }

  /// Throws, like CudfPlanNode::serialize(). The core base class would write
  /// its fields under a name that has no deserializer.
  folly::dynamic serialize() const override {
    VELOX_UNSUPPORTED("CudfLocalPartition plan node is not serializable");
  }

  /// Returns a cuDF local partition that partitions like 'node' and reads
  /// from 'sources'. Throws if unsupportedReason() has a reason for 'node'.
  static std::shared_ptr<const CudfLocalPartitionNode> create(
      const core::LocalPartitionNode& node,
      std::vector<core::PlanNodePtr> sources);

  /// Returns the same partition over 'sources', with the same ID. Throws
  /// unless each source has the type of the source it replaces.
  core::PlanNodePtr withSources(std::vector<core::PlanNodePtr> sources) const;

 private:
  // Preserve opaque partition specs without retaining a CPU plan node.
  explicit CudfLocalPartitionNode(const core::LocalPartitionNode& node)
      : LocalPartitionNode(node) {
    checkSupported();
  }

  // Throws if unsupportedReason() has a reason for this node.
  void checkSupported() const;
};

/// Skips 'offset' rows and keeps the next 'count'. A final limit runs in one
/// driver. A partial limit applies to each driver by itself.
class CudfLimitNode : public CudfUnaryPlanNode {
 public:
  /// Throws if 'count' is not positive, as core::LimitNode does.
  CudfLimitNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      int64_t offset,
      int64_t count,
      bool isPartial);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfLimitNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfLimit";
  }

  int64_t offset() const {
    return offset_;
  }

  int64_t count() const {
    return count_;
  }

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  bool isPartial() const {
    return isPartial_;
  }

 private:
  void addDetails(std::stringstream& stream) const override {
    stream << "offset=" << offset_ << ", count=" << count_;
  }

  const int64_t offset_;
  const int64_t count_;
  const bool isPartial_;
};

/// Concatenates small input batches, so that the operator above it gets
/// fewer, larger batches.
class CudfBatchConcatNode : public CudfUnaryPlanNode {
 public:
  CudfBatchConcatNode(const core::PlanNodeId& id, core::PlanNodePtr source);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfBatchConcatNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfBatchConcat";
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}
};

/// Appends a column of IDs that are unique within the query.
/// 'taskUniqueId' keeps the IDs of different tasks apart.
class CudfAssignUniqueIdNode : public CudfUnaryPlanNode {
 public:
  /// The output has the columns of 'source' followed by the BIGINT column of
  /// IDs, named 'idName'.
  CudfAssignUniqueIdNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      const std::string& idName,
      int32_t taskUniqueId);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfAssignUniqueIdNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfAssignUniqueId";
  }

  int32_t taskUniqueId() const {
    return taskUniqueId_;
  }

 private:
  void addDetails(std::stringstream& stream) const override {
    stream << "taskUniqueId=" << taskUniqueId_;
  }

  const int32_t taskUniqueId_;
};

/// Appends one boolean column that is true for the first row of each
/// distinct value of 'distinctKeys'. Has no masks.
class CudfMarkDistinctNode : public CudfUnaryPlanNode {
 public:
  /// The output has the columns of 'source' followed by the BOOLEAN marker
  /// column, named 'markerName'.
  CudfMarkDistinctNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      const std::string& markerName,
      std::vector<core::FieldAccessTypedExprPtr> distinctKeys);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfMarkDistinctNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfMarkDistinct";
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const std::vector<core::FieldAccessTypedExprPtr>& distinctKeys() const {
    return distinctKeys_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<core::FieldAccessTypedExprPtr> distinctKeys_;
};

/// Fails if its input has more than one row, and produces one row of nulls
/// if its input is empty.
class CudfEnforceSingleRowNode : public CudfUnaryPlanNode {
 public:
  CudfEnforceSingleRowNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfEnforceSingleRowNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfEnforceSingleRow";
  }

  bool requiresSingleThread() const override {
    return true;
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}
};

/// Produces one copy of the input for each grouping set, with a group ID
/// column that tells the copies apart.
class CudfGroupIdNode : public CudfUnaryPlanNode {
 public:
  /// The output has the output columns of 'groupingKeyInfos', then
  /// 'aggregationInputs', then the BIGINT group ID column, named
  /// 'groupIdName'.
  CudfGroupIdNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      std::vector<std::vector<std::string>> groupingSets,
      std::vector<core::GroupIdNode::GroupingKeyInfo> groupingKeyInfos,
      std::vector<core::FieldAccessTypedExprPtr> aggregationInputs,
      const std::string& groupIdName,
      int32_t numGroupingKeys);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfGroupIdNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfGroupId";
  }

  const std::vector<std::vector<std::string>>& groupingSets() const {
    return groupingSets_;
  }

  const std::vector<core::GroupIdNode::GroupingKeyInfo>& groupingKeyInfos()
      const {
    return groupingKeyInfos_;
  }

  const std::vector<core::FieldAccessTypedExprPtr>& aggregationInputs() const {
    return aggregationInputs_;
  }

  int32_t numGroupingKeys() const {
    return numGroupingKeys_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<std::vector<std::string>> groupingSets_;
  const std::vector<core::GroupIdNode::GroupingKeyInfo> groupingKeyInfos_;
  const std::vector<core::FieldAccessTypedExprPtr> aggregationInputs_;
  const int32_t numGroupingKeys_;
};

/// Evaluates window functions with cuDF. 'inputsSorted' says that the input
/// is already sorted on the partition keys and then the sorting keys.
class CudfWindowNode : public CudfUnaryPlanNode {
 public:
  /// The output has the columns of 'source' followed by one column for each
  /// window function, named by 'windowColumnNames', with the type of its
  /// call. Throws if unsupportedReason() has a reason for the window.
  CudfWindowNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      std::vector<core::FieldAccessTypedExprPtr> partitionKeys,
      std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
      std::vector<core::SortOrder> sortingOrders,
      const std::vector<std::string>& windowColumnNames,
      std::vector<core::WindowNode::Function> windowFunctions,
      bool inputsSorted);

  /// Returns why cuDF cannot run a window with these keys and functions over
  /// an input of 'inputType', or std::nullopt if it can. Defined in
  /// CudfWindow.cpp, beside the frame and type helpers that it shares with the
  /// operator.
  static std::optional<std::string> unsupportedReason(
      const RowTypePtr& inputType,
      const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys,
      const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys,
      const std::vector<core::SortOrder>& sortingOrders,
      const std::vector<core::WindowNode::Function>& windowFunctions);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfWindowNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfWindow";
  }

  const RowTypePtr& inputType() const {
    return sources_[0]->outputType();
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<core::SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  const std::vector<core::WindowNode::Function>& windowFunctions() const {
    return windowFunctions_;
  }

  bool inputsSorted() const {
    return inputsSorted_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<core::FieldAccessTypedExprPtr> partitionKeys_;
  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<core::SortOrder> sortingOrders_;
  const std::vector<core::WindowNode::Function> windowFunctions_;
  const bool inputsSorted_;
};

/// Converts Velox vectors to cuDF vectors. Marks where a plan moves from the
/// CPU to the GPU.
class CudfFromVeloxNode : public CudfPlanNode {
 public:
  CudfFromVeloxNode(const core::PlanNodeId& id, core::PlanNodePtr source)
      : CudfPlanNode(id), sources_{std::move(source)} {}

  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  CudfPlanNodeTraits cudfTraits() const override {
    return {{InputRepresentation::kVelox}, VectorRepresentation::kCudf, {}};
  }

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override;

  std::string_view name() const override {
    return "CudfFromVelox";
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}

  std::vector<core::PlanNodePtr> sources_;
};

/// Converts cuDF vectors to Velox vectors. Marks where a plan moves from the
/// GPU to the CPU.
class CudfToVeloxNode : public CudfPlanNode {
 public:
  CudfToVeloxNode(const core::PlanNodeId& id, core::PlanNodePtr source)
      : CudfPlanNode(id), sources_{std::move(source)} {}

  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  CudfPlanNodeTraits cudfTraits() const override {
    return {{InputRepresentation::kCudf}, VectorRepresentation::kVelox, {}};
  }

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override;

  std::string_view name() const override {
    return "CudfToVelox";
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}

  std::vector<core::PlanNodePtr> sources_;
};

} // namespace facebook::velox::cudf_velox
