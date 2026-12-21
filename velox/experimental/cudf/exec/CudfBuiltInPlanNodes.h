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
    return {{VectorRepresentation::kCudf}, VectorRepresentation::kCudf};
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

  // Returns a copy of this node, of class Node, that reads from 'sources'.
  // Throws unless there is one source with the type of the current source.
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

  // The one source. Not const, so that copyWithSources() can replace it in
  // the copy.
  std::vector<core::PlanNodePtr> sources_;
  // Derived by the constructor of the subclass or checked by it.
  const RowTypePtr outputType_;
};

/// One cuDF plan node for the Filter, Project, or fused Filter+Project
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

  /// Whether the node filters, which is when it has a filter expression.
  bool hasFilter() const {
    return filter_ != nullptr;
  }

  /// Whether the node projects. A node that does not project produces the
  /// columns of its source.
  bool hasProject() const {
    return projectNodeId_.has_value();
  }

  /// The ID of the core FilterNode this node stands for, if it filters. The
  /// operator reports its filter statistics under this ID.
  const std::optional<core::PlanNodeId>& filterNodeId() const {
    return filterNodeId_;
  }

  /// The ID of the core ProjectNode this node stands for, if it projects.
  const std::optional<core::PlanNodeId>& projectNodeId() const {
    return projectNodeId_;
  }

  /// The BOOLEAN filter expression, or null for a node that does not filter.
  const core::TypedExprPtr& filter() const {
    return filter_;
  }

  /// One expression for each output column, or empty for a node that does
  /// not project.
  const std::vector<core::TypedExprPtr>& projections() const {
    return projections_;
  }

  /// Whether the projections only take fields out of ROW columns, as a core
  /// LazyDereferenceNode does.
  bool isLazyDereference() const {
    return lazyDereference_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Set together with 'filter_'.
  const std::optional<core::PlanNodeId> filterNodeId_;
  // Set for a node that projects.
  const std::optional<core::PlanNodeId> projectNodeId_;
  // Null for a node that does not filter.
  const core::TypedExprPtr filter_;
  // Empty for a node that does not project.
  const std::vector<core::TypedExprPtr> projections_;
  // Only for a projection without a filter.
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

  /// Which part of a multi-step aggregation this node runs. Decides whether
  /// the aggregates read raw input or state, and produce state or results.
  core::AggregationNode::Step step() const {
    return step_;
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  /// Columns of the source. Empty for a global aggregation.
  const std::vector<core::FieldAccessTypedExprPtr>& groupingKeys() const {
    return groupingKeys_;
  }

  /// One aggregate for each output column after the grouping keys.
  const std::vector<core::AggregationNode::Aggregate>& aggregates() const {
    return aggregates_;
  }

  /// Whether rows with a NULL grouping key are dropped.
  bool ignoreNullKeys() const {
    return ignoreNullKeys_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Decides whether the aggregates read raw input or state.
  const core::AggregationNode::Step step_;
  // Empty for a global aggregation.
  const std::vector<core::FieldAccessTypedExprPtr> groupingKeys_;
  // In output column order, after the grouping keys.
  const std::vector<core::AggregationNode::Aggregate> aggregates_;
  // Drops rows with a NULL grouping key.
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
        {VectorRepresentation::kCudf, VectorRepresentation::kCudf},
        VectorRepresentation::kCudf};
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

  /// Which rows of each side the join keeps.
  core::JoinType joinType() const {
    return joinType_;
  }

  /// Whether a semi project or anti join follows the NULL rules of IN: a
  /// NULL key on either side can make the match unknown.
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

  /// The join keys of the probe side, paired by position with rightKeys().
  const std::vector<core::FieldAccessTypedExprPtr>& leftKeys() const {
    return leftKeys_;
  }

  /// The join keys of the build side.
  const std::vector<core::FieldAccessTypedExprPtr>& rightKeys() const {
    return rightKeys_;
  }

  /// The condition that matched rows must also meet, over columns of both
  /// sides. Null if there is none.
  const core::TypedExprPtr& filter() const {
    return filter_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Which rows of each side the join keeps.
  const core::JoinType joinType_;
  // Only for semi project and anti joins.
  const bool nullAware_;
  // Columns of the probe side, paired by position with 'rightKeys_'.
  const std::vector<core::FieldAccessTypedExprPtr> leftKeys_;
  // Columns of the build side.
  const std::vector<core::FieldAccessTypedExprPtr> rightKeys_;
  // Null if the join has no filter.
  const core::TypedExprPtr filter_;
  // The probe side, then the build side.
  std::vector<core::PlanNodePtr> sources_;
  // Checked against the sources and the join type by the constructor.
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
        {VectorRepresentation::kCudf, VectorRepresentation::kCudf},
        VectorRepresentation::kCudf};
  }

  /// Whether cuDF can evaluate the join condition.
  std::optional<std::string> unsupportedReasonForSession(
      const core::QueryCtx& queryCtx) const override;

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override;

  std::string_view name() const override {
    return "CudfNestedLoopJoin";
  }

  /// Which rows of each side the join keeps.
  core::JoinType joinType() const {
    return joinType_;
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  /// The condition over columns of both sides. Null for a cross join.
  const core::TypedExprPtr& joinCondition() const {
    return joinCondition_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Which rows of each side the join keeps.
  const core::JoinType joinType_;
  // Null for a cross join.
  const core::TypedExprPtr joinCondition_;
  // The probe side, then the build side.
  std::vector<core::PlanNodePtr> sources_;
  // Checked against the sources and the join type by the constructor.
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

  /// The columns the rows are ordered by, most significant first.
  const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  /// One order for each sorting key.
  const std::vector<core::SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  /// Whether each driver sorts only its own input.
  bool isPartial() const {
    return isPartial_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Most significant first.
  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys_;
  // One order for each sorting key.
  const std::vector<core::SortOrder> sortingOrders_;
  // True when each driver sorts only its own input.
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

  /// The columns the rows are ordered by, most significant first.
  const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  /// One order for each sorting key.
  const std::vector<core::SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  /// The number of rows to keep.
  int64_t count() const {
    return count_;
  }

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  /// Whether each driver keeps the first rows of its own input.
  bool isPartial() const {
    return isPartial_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Most significant first.
  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys_;
  // One order for each sorting key.
  const std::vector<core::SortOrder> sortingOrders_;
  // Positive.
  const int64_t count_;
  // True when each driver keeps the first rows of its own input.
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

  /// The function that ranks the rows of a partition: row_number, rank or
  /// dense_rank.
  core::TopNRowNumberNode::RankFunction rankFunction() const {
    return rankFunction_;
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  /// Columns of the source. Empty when all rows are one partition.
  const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  /// The columns the rows are ordered by, most significant first.
  const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  /// One order for each sorting key.
  const std::vector<core::SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  /// The largest rank to keep in each partition.
  int32_t limit() const {
    return limit_;
  }

  /// Whether the output has the rank column after the columns of the source.
  bool generateRowNumber() const {
    return generateRowNumber_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // row_number, rank or dense_rank.
  const core::TopNRowNumberNode::RankFunction rankFunction_;
  // Empty when all rows are one partition.
  const std::vector<core::FieldAccessTypedExprPtr> partitionKeys_;
  // Most significant first.
  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys_;
  // One order for each sorting key.
  const std::vector<core::SortOrder> sortingOrders_;
  // Positive.
  const int32_t limit_;
  // True when the output has the rank column.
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

  /// Columns of the source. Empty when all rows are one partition.
  const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  /// The largest row number to keep in each partition, if set.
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

  // Empty when all rows are one partition.
  const std::vector<core::FieldAccessTypedExprPtr> partitionKeys_;
  // Unset keeps every row.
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

  /// Returns false. The core base class supports barriers, but
  /// CudfLocalPartition does not implement startDrain().
  bool supportsBarrier() const override {
    return false;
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

  /// The number of leading rows to skip.
  int64_t offset() const {
    return offset_;
  }

  /// The number of rows to keep after the skipped ones.
  int64_t count() const {
    return count_;
  }

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  /// Whether the limit applies to each driver by itself.
  bool isPartial() const {
    return isPartial_;
  }

 private:
  void addDetails(std::stringstream& stream) const override {
    stream << "offset=" << offset_ << ", count=" << count_;
  }

  // Rows to skip before the first kept row.
  const int64_t offset_;
  // Positive.
  const int64_t count_;
  // True when the limit applies to each driver by itself.
  const bool isPartial_;
};

/// Concatenates small input batches, so that the operator above it gets
/// fewer, larger batches.
class CudfBatchConcatNode : public CudfUnaryPlanNode {
 public:
  /// The output has the type of 'source'.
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

  /// A number that differs between the tasks of a query. It goes into the
  /// high bits of every ID, so that the IDs of two tasks never collide. The
  /// operator takes the one of the task's plan fragment when that is set.
  int32_t taskUniqueId() const {
    return taskUniqueId_;
  }

 private:
  void addDetails(std::stringstream& stream) const override {
    stream << "taskUniqueId=" << taskUniqueId_;
  }

  // Differs between the tasks of a query.
  const int32_t taskUniqueId_;
};

/// Appends one boolean column that is true for the first row of each
/// distinct value of 'distinctKeys'. Has no masks.
class CudfMarkDistinctNode : public CudfUnaryPlanNode {
 public:
  /// The output has the columns of 'source' followed by the BOOLEAN marker
  /// column, named 'markerName'. 'distinctKeys' are one or more columns of
  /// 'source'.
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

  /// The columns whose combined value is marked on its first occurrence.
  const std::vector<core::FieldAccessTypedExprPtr>& distinctKeys() const {
    return distinctKeys_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Columns of the source.
  const std::vector<core::FieldAccessTypedExprPtr> distinctKeys_;
};

/// Fails if its input has more than one row, and produces one row of nulls
/// if its input is empty.
class CudfEnforceSingleRowNode : public CudfUnaryPlanNode {
 public:
  /// The output has the type of 'source'.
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
  /// 'groupIdName'. Takes two or more grouping sets, as core::GroupIdNode
  /// does.
  CudfGroupIdNode(
      const core::PlanNodeId& id,
      core::PlanNodePtr source,
      std::vector<std::vector<std::string>> groupingSets,
      std::vector<core::GroupIdNode::GroupingKeyInfo> groupingKeyInfos,
      std::vector<core::FieldAccessTypedExprPtr> aggregationInputs,
      const std::string& groupIdName);

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override {
    return copyWithSources<CudfGroupIdNode>(std::move(sources));
  }

  std::string_view name() const override {
    return "CudfGroupId";
  }

  /// The output names of the grouping keys in each grouping set. A key that
  /// a set leaves out is NULL in the copy for that set.
  const std::vector<std::vector<std::string>>& groupingSets() const {
    return groupingSets_;
  }

  /// The input column and the output name of each grouping key.
  const std::vector<core::GroupIdNode::GroupingKeyInfo>& groupingKeyInfos()
      const {
    return groupingKeyInfos_;
  }

  /// The columns that every copy carries unchanged for the aggregation
  /// above.
  const std::vector<core::FieldAccessTypedExprPtr>& aggregationInputs() const {
    return aggregationInputs_;
  }

  /// The number of leading output columns that are grouping keys.
  int32_t numGroupingKeys() const {
    return groupingKeyInfos_.size();
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Output names of the grouping keys in each set.
  const std::vector<std::vector<std::string>> groupingSets_;
  // Input column and output name of each grouping key.
  const std::vector<core::GroupIdNode::GroupingKeyInfo> groupingKeyInfos_;
  // Carried unchanged into every copy.
  const std::vector<core::FieldAccessTypedExprPtr> aggregationInputs_;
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

  /// The type of the source, whose columns come first in the output.
  const RowTypePtr& inputType() const {
    return sources_[0]->outputType();
  }

  std::vector<core::TypedExprPtr> comparisonKeys() const override;

  /// Columns of the source. Empty when all rows are one partition.
  const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  /// The order of the rows within a partition. May be empty.
  const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  /// One order for each sorting key.
  const std::vector<core::SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  /// One function for each output column after the columns of the source.
  const std::vector<core::WindowNode::Function>& windowFunctions() const {
    return windowFunctions_;
  }

  /// Whether the input is already sorted on the partition keys and then the
  /// sorting keys, so that the operator does not sort it.
  bool inputsSorted() const {
    return inputsSorted_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Empty when all rows are one partition.
  const std::vector<core::FieldAccessTypedExprPtr> partitionKeys_;
  // May be empty.
  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys_;
  // One order for each sorting key.
  const std::vector<core::SortOrder> sortingOrders_;
  // In output column order, after the columns of the source.
  const std::vector<core::WindowNode::Function> windowFunctions_;
  // True when the operator does not have to sort.
  const bool inputsSorted_;
};

/// Converts Velox vectors to cuDF vectors. Marks where a plan moves from the
/// CPU to the GPU.
class CudfFromVeloxNode : public CudfPlanNode {
 public:
  /// The output has the type of 'source'.
  CudfFromVeloxNode(const core::PlanNodeId& id, core::PlanNodePtr source)
      : CudfPlanNode(id), sources_{std::move(source)} {
    VELOX_USER_CHECK_NOT_NULL(sources_[0], "CudfFromVelox must have a source");
  }

  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  CudfPlanNodeTraits cudfTraits() const override {
    return {{VectorRepresentation::kVelox}, VectorRepresentation::kCudf};
  }

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override;

  std::string_view name() const override {
    return "CudfFromVelox";
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}

  // The one source, which produces Velox vectors.
  std::vector<core::PlanNodePtr> sources_;
};

/// Converts cuDF vectors to Velox vectors. Marks where a plan moves from the
/// GPU to the CPU.
class CudfToVeloxNode : public CudfPlanNode {
 public:
  /// The output has the type of 'source'.
  CudfToVeloxNode(const core::PlanNodeId& id, core::PlanNodePtr source)
      : CudfPlanNode(id), sources_{std::move(source)} {
    VELOX_USER_CHECK_NOT_NULL(sources_[0], "CudfToVelox must have a source");
  }

  const std::vector<core::PlanNodePtr>& sources() const override {
    return sources_;
  }

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  CudfPlanNodeTraits cudfTraits() const override {
    return {{VectorRepresentation::kCudf}, VectorRepresentation::kVelox};
  }

  core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const override;

  std::string_view name() const override {
    return "CudfToVelox";
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}

  // The one source, which produces cuDF vectors.
  std::vector<core::PlanNodePtr> sources_;
};

} // namespace facebook::velox::cudf_velox
