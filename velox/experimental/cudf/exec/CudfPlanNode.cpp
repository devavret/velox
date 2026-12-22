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
#include "velox/experimental/cudf/exec/CudfAggregation.h"
#include "velox/experimental/cudf/exec/CudfBuiltInPlanNodes.h"
#include "velox/experimental/cudf/exec/CudfFilterProject.h"
#include "velox/experimental/cudf/exec/CudfPlanNode.h"
#include "velox/experimental/cudf/exec/TableScanPlacement.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstExpressionUtils.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/common/memory/Memory.h"
#include "velox/core/FixedPointPlanNodes.h"
#include "velox/exec/HashPartitionFunction.h"
#include "velox/exec/RoundRobinPartitionFunction.h"
#include "velox/expression/ExprOptimizer.h"

#include <folly/String.h>

#include <algorithm>
#include <functional>
#include <mutex>
#include <typeinfo>
#include <unordered_set>

namespace facebook::velox::cudf_velox {
namespace {
using Descriptor = std::shared_ptr<const CudfPlanNodeDescriptor>;
std::mutex descriptorMutex;
std::vector<std::pair<std::string, Descriptor>> descriptors;

Descriptor findDescriptor(const core::PlanNode& node) {
  std::vector<std::pair<std::string, Descriptor>> snapshot;
  {
    std::lock_guard lock(descriptorMutex);
    snapshot = descriptors;
  }
  for (const auto& [name, descriptor] : snapshot) {
    if (descriptor->canHandle(node)) {
      return descriptor;
    }
  }
  return nullptr;
}

// The operators index the sorting orders by sorting key, so a node with
// fewer orders than keys would read past the end.
void checkSortingKeys(
    std::string_view nodeName,
    const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys,
    const std::vector<core::SortOrder>& sortingOrders) {
  VELOX_USER_CHECK(
      !sortingKeys.empty(), "{} must specify sorting keys", nodeName);
  VELOX_USER_CHECK_EQ(
      sortingKeys.size(),
      sortingOrders.size(),
      "Number of sorting keys and sorting orders in {} must be the same",
      nodeName);
  std::unordered_set<std::string> names;
  for (const auto& sortingKey : sortingKeys) {
    VELOX_USER_CHECK_NOT_NULL(
        sortingKey, "{} sorting keys must not be null", nodeName);
    VELOX_USER_CHECK(
        names.insert(sortingKey->name()).second,
        "{} must specify unique sorting keys. Found duplicate key: {}",
        nodeName,
        sortingKey->name());
  }
}

// Returns the output type of 'source', for a node whose output has the
// columns of its source.
const RowTypePtr& sourceType(
    std::string_view nodeName,
    const core::PlanNodePtr& source) {
  VELOX_USER_CHECK_NOT_NULL(source, "{} must have a source", nodeName);
  return source->outputType();
}

// Returns the output type of a CudfFilterProjectNode: a column for each
// projection if the node projects, the columns of 'source' if it does not.
RowTypePtr filterProjectOutputType(
    const core::PlanNodePtr& source,
    bool projects,
    const std::vector<std::string>& names,
    const std::vector<core::TypedExprPtr>& projections) {
  const auto& inputType = sourceType("CudfFilterProject", source);
  if (!projects) {
    VELOX_USER_CHECK(
        projections.empty(),
        "CudfFilterProject projections must come with a project node ID");
    VELOX_USER_CHECK(
        names.empty(),
        "CudfFilterProject column names must come with a project node ID");
    return inputType;
  }
  VELOX_USER_CHECK_EQ(
      names.size(),
      projections.size(),
      "CudfFilterProject must have one column name for each projection");
  std::vector<TypePtr> types;
  types.reserve(projections.size());
  for (const auto& projection : projections) {
    VELOX_USER_CHECK_NOT_NULL(
        projection, "CudfFilterProject projections must not be null");
    types.push_back(projection->type());
  }
  return ROW(std::vector<std::string>(names), std::move(types));
}

// Returns the columns of 'source', followed by a column of 'type' named
// 'name' if that is set.
RowTypePtr withAppendedColumn(
    std::string_view nodeName,
    const core::PlanNodePtr& source,
    const std::optional<std::string>& name,
    const TypePtr& type) {
  const auto& columns = sourceType(nodeName, source);
  if (!name.has_value()) {
    return columns;
  }
  return columns->unionWith(std::vector<std::string>{name.value()}, type);
}

// Returns the grouping keys followed by one column for each aggregate, with
// the type of its call, as core::AggregationNode derives its output type.
RowTypePtr aggregationOutputType(
    const std::vector<core::FieldAccessTypedExprPtr>& groupingKeys,
    const std::vector<std::string>& aggregateNames,
    const std::vector<core::AggregationNode::Aggregate>& aggregates) {
  VELOX_USER_CHECK_EQ(
      aggregateNames.size(),
      aggregates.size(),
      "Number of aggregate names and aggregates in CudfAggregation must be the same");
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  for (const auto& key : groupingKeys) {
    VELOX_USER_CHECK_NOT_NULL(
        key, "CudfAggregation grouping keys must not be null");
    names.push_back(key->name());
    types.push_back(key->type());
  }
  for (size_t i = 0; i < aggregates.size(); ++i) {
    VELOX_USER_CHECK_NOT_NULL(
        aggregates[i].call, "CudfAggregation aggregates must have a call");
    names.push_back(aggregateNames[i]);
    types.push_back(aggregates[i].call->type());
  }
  return ROW(std::move(names), std::move(types));
}

// Returns the grouping keys under their output names, then the aggregation
// inputs, then the BIGINT group ID, as core::GroupIdNode derives its output
// type.
RowTypePtr groupIdOutputType(
    const std::vector<core::GroupIdNode::GroupingKeyInfo>& groupingKeyInfos,
    const std::vector<core::FieldAccessTypedExprPtr>& aggregationInputs,
    const std::string& groupIdName) {
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  for (const auto& info : groupingKeyInfos) {
    VELOX_USER_CHECK_NOT_NULL(
        info.input, "CudfGroupId grouping keys must not be null");
    names.push_back(info.output);
    types.push_back(info.input->type());
  }
  for (const auto& input : aggregationInputs) {
    VELOX_USER_CHECK_NOT_NULL(
        input, "CudfGroupId aggregation inputs must not be null");
    names.push_back(input->name());
    types.push_back(input->type());
  }
  names.push_back(groupIdName);
  types.push_back(BIGINT());
  return ROW(std::move(names), std::move(types));
}

// Returns the columns of 'source' followed by one column for each window
// function, with the type of its call, as core::WindowNode derives its
// output type.
RowTypePtr windowOutputType(
    const core::PlanNodePtr& source,
    const std::vector<std::string>& windowColumnNames,
    const std::vector<core::WindowNode::Function>& windowFunctions) {
  const auto& columns = sourceType("CudfWindow", source);
  VELOX_USER_CHECK_EQ(
      windowColumnNames.size(),
      windowFunctions.size(),
      "Number of window column names and window functions in CudfWindow must be the same");
  auto names = columns->names();
  auto types = columns->children();
  for (size_t i = 0; i < windowFunctions.size(); ++i) {
    VELOX_USER_CHECK_NOT_NULL(
        windowFunctions[i].functionCall,
        "CudfWindow window functions must have a call");
    names.push_back(windowColumnNames[i]);
    types.push_back(windowFunctions[i].functionCall->type());
  }
  return ROW(std::move(names), std::move(types));
}

// Checks the output type of a join. Each output column is a column of
// exactly one source and has its type, and a semi project join appends a
// BOOLEAN match column whose name is in neither source, as in
// core::AbstractJoinNode::validate() and the core::NestedLoopJoinNode
// constructor. 'keepsProbeColumns' and 'keepsBuildColumns' say which sides an
// output column may come from. The nested loop join passes true for both and
// keeps build columns out of a left semi project join in unsupportedReason().
void checkJoinOutputType(
    std::string_view nodeName,
    core::JoinType joinType,
    const RowTypePtr& probeType,
    const RowTypePtr& buildType,
    const RowTypePtr& outputType,
    bool keepsProbeColumns,
    bool keepsBuildColumns) {
  VELOX_USER_CHECK_NOT_NULL(
      outputType, "{} must have an output type", nodeName);
  auto numColumns = outputType->size();
  if (core::isLeftSemiProjectJoin(joinType) ||
      core::isRightSemiProjectJoin(joinType)) {
    VELOX_USER_CHECK_GT(
        numColumns,
        0,
        "{} output type must end with the match column",
        nodeName);
    --numColumns;
    const auto& name = outputType->nameOf(numColumns);
    VELOX_USER_CHECK(
        outputType->childAt(numColumns)->isBoolean(),
        "{} match column must be BOOLEAN: {} is {}",
        nodeName,
        name,
        outputType->childAt(numColumns)->toString());
    VELOX_USER_CHECK(
        !probeType->containsChild(name),
        "{} match column must not have the name of a probe column: {}",
        nodeName,
        name);
    VELOX_USER_CHECK(
        !buildType->containsChild(name),
        "{} match column must not have the name of a build column: {}",
        nodeName,
        name);
  }
  for (uint32_t i = 0; i < numColumns; ++i) {
    const auto& name = outputType->nameOf(i);
    const auto probeIndex = probeType->getChildIdxIfExists(name);
    const auto buildIndex = buildType->getChildIdxIfExists(name);
    VELOX_USER_CHECK(
        !(probeIndex.has_value() && buildIndex.has_value()),
        "{} output column must not be a column of both sources: {}",
        nodeName,
        name);
    TypePtr sourceColumnType;
    if (keepsProbeColumns && probeIndex.has_value()) {
      sourceColumnType = probeType->childAt(probeIndex.value());
    } else if (keepsBuildColumns && buildIndex.has_value()) {
      sourceColumnType = buildType->childAt(buildIndex.value());
    }
    VELOX_USER_CHECK_NOT_NULL(
        sourceColumnType,
        "{} output column must be a column of a source that the join type keeps: {}",
        nodeName,
        name);
    VELOX_USER_CHECK(
        sourceColumnType->equivalent(*outputType->childAt(i)),
        "{} output column must have the type of its source column: {} is {}, the source has {}",
        nodeName,
        name,
        outputType->childAt(i)->toString(),
        sourceColumnType->toString());
  }
}

// Writes the names of 'keys' separated by commas.
void addKeys(
    std::stringstream& stream,
    const std::vector<core::FieldAccessTypedExprPtr>& keys) {
  for (size_t i = 0; i < keys.size(); ++i) {
    stream << (i > 0 ? ", " : "") << keys[i]->name();
  }
}

// Writes each sorting key with its order, for example "a ASC NULLS LAST".
void addSortingKeys(
    std::stringstream& stream,
    const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys,
    const std::vector<core::SortOrder>& sortingOrders) {
  for (size_t i = 0; i < sortingKeys.size(); ++i) {
    stream << (i > 0 ? ", " : "") << sortingKeys[i]->name() << " "
           << sortingOrders[i].toString();
  }
}

// Returns 'expression', or the first expression within it, whose type or
// nested type provides custom comparison, or nullptr if there is none.
core::TypedExprPtr findCustomComparison(const core::TypedExprPtr& expression) {
  // The input row holds every column, not just the ones the expression reads.
  if (expression->isInputKind()) {
    return nullptr;
  }
  if (containsCustomComparison(expression->type())) {
    return expression;
  }
  for (const auto& input : expression->inputs()) {
    if (auto found = findCustomComparison(input)) {
      return found;
    }
  }
  return nullptr;
}

std::vector<core::TypedExprPtr> toComparisonKeys(
    const std::vector<core::FieldAccessTypedExprPtr>& first,
    const std::vector<core::FieldAccessTypedExprPtr>& second) {
  std::vector<core::TypedExprPtr> keys(first.begin(), first.end());
  keys.insert(keys.end(), second.begin(), second.end());
  return keys;
}

// Returns whether rank and dense_rank can compare a key of 'type' for
// equality.
bool supportsRankKey(const TypePtr& type, bool sortingKey) {
  if (type->providesCustomComparison() ||
      (sortingKey && (type->isArray() || type->isMap()))) {
    return false;
  }
  for (uint32_t i = 0; i < type->size(); ++i) {
    if (!supportsRankKey(type->childAt(i), sortingKey)) {
      return false;
    }
  }
  return true;
}

CudfPlanNodeTraits deviceTraits(size_t sources) {
  return {
      std::vector<VectorRepresentation>(sources, VectorRepresentation::kCudf),
      VectorRepresentation::kCudf};
}

// Throws unless 'traits' has one input per source of 'node'.
void checkInputContract(
    const CudfPlanNodeTraits& traits,
    const core::PlanNode& node) {
  VELOX_USER_CHECK_EQ(
      traits.inputs.size(),
      node.sources().size(),
      "Incorrect input contract for {} ({})",
      node.name(),
      node.id());
}
} // namespace

void registerCudfPlanNodeDescriptor(std::string name, Descriptor descriptor) {
  VELOX_USER_CHECK_NOT_NULL(
      descriptor, "cuDF plan descriptor must not be null: {}", name);
  std::lock_guard lock(descriptorMutex);
  VELOX_USER_CHECK(
      std::none_of(
          descriptors.begin(),
          descriptors.end(),
          [&](const auto& entry) { return entry.first == name; }),
      "cuDF plan descriptor already registered: {}",
      name);
  descriptors.emplace_back(std::move(name), std::move(descriptor));
}

void unregisterCudfPlanNodeDescriptor(const std::string& name) {
  std::lock_guard lock(descriptorMutex);
  std::erase_if(
      descriptors, [&](const auto& entry) { return entry.first == name; });
}

namespace {

// What a session rule needs to fold the constants of an expression: a QueryCtx
// and a memory pool. The QueryCtx of the caller is const, so folding runs on a
// private one with the same QueryConfig. The folded constants are freed with
// this object.
class FoldingContext {
 public:
  explicit FoldingContext(const core::QueryCtx& queryCtx)
      : queryCtx_(
            core::QueryCtx::create(
                nullptr,
                core::QueryConfig{queryCtx.queryConfig().rawConfigsCopy()})),
        pool_(memory::memoryManager()->addLeafPool()) {}

  core::QueryCtx* queryCtx() const {
    return queryCtx_.get();
  }

  memory::MemoryPool* pool() const {
    return pool_.get();
  }

 private:
  const std::shared_ptr<core::QueryCtx> queryCtx_;
  const std::shared_ptr<memory::MemoryPool> pool_;
};

} // namespace

CudfFilterProjectNode::CudfFilterProjectNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    std::optional<core::PlanNodeId> filterNodeId,
    std::optional<core::PlanNodeId> projectNodeId,
    core::TypedExprPtr filter,
    const std::vector<std::string>& names,
    std::vector<core::TypedExprPtr> projections,
    bool lazyDereference)
    : CudfUnaryPlanNode(
          id,
          source,
          filterProjectOutputType(
              source,
              projectNodeId.has_value(),
              names,
              projections)),
      filterNodeId_(std::move(filterNodeId)),
      projectNodeId_(std::move(projectNodeId)),
      filter_(std::move(filter)),
      projections_(std::move(projections)),
      lazyDereference_(lazyDereference) {
  VELOX_USER_CHECK(
      filter_ != nullptr || projectNodeId_.has_value(),
      "CudfFilterProject must have a filter or a project node ID");
  VELOX_USER_CHECK(
      filter_ == nullptr || filterNodeId_.has_value(),
      "CudfFilterProject filter must come with a filter node ID");
  VELOX_USER_CHECK(
      filter_ != nullptr || !filterNodeId_.has_value(),
      "CudfFilterProject filter node ID must come with a filter");
  if (filter_ != nullptr) {
    VELOX_USER_CHECK(
        filter_->type()->isBoolean(),
        "CudfFilterProject filter must be BOOLEAN: {}",
        filter_->type()->toString());
  }
  VELOX_USER_CHECK(
      !lazyDereference_ || projectNodeId_.has_value(),
      "CudfFilterProject lazy dereference must be a projection");
  VELOX_USER_CHECK(
      !lazyDereference_ || filter_ == nullptr,
      "CudfFilterProject lazy dereference must not have a filter");
  const auto unsupported =
      unsupportedReason(sources_[0]->outputType(), filter_, projections_);
  VELOX_USER_CHECK(!unsupported.has_value(), "{}", unsupported.value_or(""));
}

// static
std::optional<std::string> CudfFilterProjectNode::unsupportedReason(
    const RowTypePtr& inputType,
    const core::TypedExprPtr& filter,
    const std::vector<core::TypedExprPtr>& projections) {
  // cuDF sizes an expression result from an input column. Over a zero-column
  // input a filter has nothing to evaluate against, and only constant
  // projections, which CudfFilterProject fills to the row count of each batch,
  // can run.
  if (inputType->size() != 0) {
    return std::nullopt;
  }
  if (filter != nullptr) {
    return "FilterProject filter over a zero-column input";
  }
  if (!std::all_of(
          projections.begin(), projections.end(), [&](const auto& projection) {
            return isConstantProjectionOverZeroColumns(inputType, projection);
          })) {
    return "FilterProject non-constant projection over a zero-column input";
  }
  return std::nullopt;
}

std::optional<std::string> CudfFilterProjectNode::unsupportedReasonForSession(
    const core::QueryCtx& queryCtx) const {
  const FoldingContext folding(queryCtx);
  if (filter_ != nullptr &&
      !canExprRunOnGpu(filter_, folding.queryCtx(), folding.pool())) {
    return "FilterProject filter cannot be evaluated by cuDF";
  }
  for (const auto& projection : projections_) {
    if (!canExprRunOnGpu(projection, folding.queryCtx(), folding.pool())) {
      return "FilterProject projections cannot be evaluated by cuDF";
    }
  }
  return std::nullopt;
}

std::optional<std::string> CudfAggregationNode::unsupportedReasonForSession(
    const core::QueryCtx& queryCtx) const {
  const FoldingContext folding(queryCtx);
  if (canBeEvaluatedByCudf(
          step_,
          groupingKeys_,
          aggregates_,
          sources_[0]->outputType(),
          folding.queryCtx(),
          folding.pool())) {
    return std::nullopt;
  }
  return "Aggregation cannot be evaluated by cuDF";
}

std::vector<core::TypedExprPtr> CudfAggregationNode::comparisonKeys() const {
  return toComparisonKeys(groupingKeys_, {});
}

std::vector<core::TypedExprPtr> CudfHashJoinNode::comparisonKeys() const {
  auto keys = toComparisonKeys(leftKeys_, rightKeys_);
  if (filter_ != nullptr) {
    keys.push_back(filter_);
  }
  return keys;
}

std::vector<core::TypedExprPtr> CudfNestedLoopJoinNode::comparisonKeys() const {
  if (joinCondition_ == nullptr) {
    return {};
  }
  return {joinCondition_};
}

std::vector<core::TypedExprPtr> CudfOrderByNode::comparisonKeys() const {
  return toComparisonKeys(sortingKeys_, {});
}

std::vector<core::TypedExprPtr> CudfTopNNode::comparisonKeys() const {
  return toComparisonKeys(sortingKeys_, {});
}

std::vector<core::TypedExprPtr> CudfTopNRowNumberNode::comparisonKeys() const {
  return toComparisonKeys(partitionKeys_, sortingKeys_);
}

std::vector<core::TypedExprPtr> CudfRowNumberNode::comparisonKeys() const {
  return toComparisonKeys(partitionKeys_, {});
}

std::vector<core::TypedExprPtr> CudfMarkDistinctNode::comparisonKeys() const {
  return toComparisonKeys(distinctKeys_, {});
}

std::vector<core::TypedExprPtr> CudfWindowNode::comparisonKeys() const {
  return toComparisonKeys(partitionKeys_, sortingKeys_);
}

std::optional<std::string> CudfHashJoinNode::unsupportedReasonForSession(
    const core::QueryCtx& queryCtx) const {
  if (filter_ == nullptr) {
    return std::nullopt;
  }
  const FoldingContext folding(queryCtx);
  if (!canJoinFilterRunOnGpu(filter_, folding.queryCtx(), folding.pool())) {
    return "HashJoin join filter cannot be evaluated by cuDF";
  }
  if (!filterRequiresAst()) {
    return std::nullopt;
  }
  // The operator builds the AST from the folded filter.
  const auto folded =
      expression::optimize(filter_, folding.queryCtx(), folding.pool());
  if (containsAstUnsupportedType(folded) ||
      hasNonAstSubexprSpanningBothSides(
          folded, sources_[0]->outputType(), sources_[1]->outputType())) {
    return fmt::format(
        "HashJoin filter cannot run as a cuDF AST, which this join type needs: {}",
        joinType_);
  }
  return std::nullopt;
}

bool CudfHashJoinNode::filterRequiresAst() const {
  return isFullJoin() || isLeftSemiFilterJoin() || isRightSemiFilterJoin() ||
      isLeftSemiProjectJoin() || isAntiJoin();
}

std::optional<std::string> CudfNestedLoopJoinNode::unsupportedReasonForSession(
    const core::QueryCtx& queryCtx) const {
  if (joinCondition_ == nullptr) {
    return std::nullopt;
  }
  const FoldingContext folding(queryCtx);
  if (canJoinFilterRunOnGpu(
          joinCondition_, folding.queryCtx(), folding.pool())) {
    return std::nullopt;
  }
  return "NestedLoopJoin filter cannot be evaluated by cuDF";
}

void CudfFilterProjectNode::addDetails(std::stringstream& stream) const {
  if (filter_ != nullptr) {
    stream << "filter: " << filter_->toString();
  }
  if (!hasProject()) {
    return;
  }
  stream << (filter_ != nullptr ? ", " : "") << "expressions: ";
  for (size_t i = 0; i < projections_.size(); ++i) {
    stream << (i > 0 ? ", " : "") << "(" << outputType_->nameOf(i) << ":"
           << outputType_->childAt(i)->toString() << ", "
           << projections_[i]->toString() << ")";
  }
}

void CudfAggregationNode::addDetails(std::stringstream& stream) const {
  stream << core::AggregationNode::toName(step_) << " ";
  if (!groupingKeys_.empty()) {
    stream << "[";
    addKeys(stream, groupingKeys_);
    stream << "] ";
  }
  for (size_t i = 0; i < aggregates_.size(); ++i) {
    const auto& aggregate = aggregates_[i];
    stream << (i > 0 ? ", " : "")
           << outputType_->nameOf(groupingKeys_.size() + i)
           << " := " << aggregate.call->toString();
    if (aggregate.distinct) {
      stream << " distinct";
    }
    if (aggregate.mask != nullptr) {
      stream << " mask: " << aggregate.mask->name();
    }
    if (!aggregate.sortingKeys.empty()) {
      stream << " ORDER BY ";
      addSortingKeys(stream, aggregate.sortingKeys, aggregate.sortingOrders);
    }
  }
}

void CudfHashJoinNode::addDetails(std::stringstream& stream) const {
  stream << core::JoinTypeName::toName(joinType_) << " ";
  for (size_t i = 0; i < leftKeys_.size(); ++i) {
    stream << (i > 0 ? " AND " : "") << leftKeys_[i]->name() << "="
           << rightKeys_[i]->name();
  }
  if (filter_ != nullptr) {
    stream << ", filter: " << filter_->toString();
  }
  if (nullAware_) {
    stream << ", null aware";
  }
}

void CudfNestedLoopJoinNode::addDetails(std::stringstream& stream) const {
  stream << core::JoinTypeName::toName(joinType_);
  if (joinCondition_ != nullptr) {
    stream << ", joinCondition: " << joinCondition_->toString();
  }
}

void CudfOrderByNode::addDetails(std::stringstream& stream) const {
  stream << (isPartial_ ? "PARTIAL " : "FINAL ");
  addSortingKeys(stream, sortingKeys_, sortingOrders_);
}

void CudfTopNNode::addDetails(std::stringstream& stream) const {
  stream << (isPartial_ ? "PARTIAL " : "FINAL ") << count_ << " ";
  addSortingKeys(stream, sortingKeys_, sortingOrders_);
}

void CudfTopNRowNumberNode::addDetails(std::stringstream& stream) const {
  stream << core::TopNRowNumberNode::toName(rankFunction_) << " ";
  if (!partitionKeys_.empty()) {
    stream << "partition by (";
    addKeys(stream, partitionKeys_);
    stream << ") ";
  }
  stream << "order by (";
  addSortingKeys(stream, sortingKeys_, sortingOrders_);
  stream << ") limit " << limit_;
  if (generateRowNumber_) {
    stream << " with row number";
  }
}

void CudfRowNumberNode::addDetails(std::stringstream& stream) const {
  if (!partitionKeys_.empty()) {
    stream << "partition by (";
    addKeys(stream, partitionKeys_);
    stream << ")";
  }
  if (limit_.has_value()) {
    if (!partitionKeys_.empty()) {
      stream << " ";
    }
    stream << "limit " << limit_.value();
  }
}

void CudfMarkDistinctNode::addDetails(std::stringstream& stream) const {
  stream << "distinct keys: [";
  addKeys(stream, distinctKeys_);
  stream << "]";
}

void CudfGroupIdNode::addDetails(std::stringstream& stream) const {
  for (size_t i = 0; i < groupingSets_.size(); ++i) {
    stream << (i > 0 ? ", " : "") << "[" << folly::join(", ", groupingSets_[i])
           << "]";
  }
}

void CudfWindowNode::addDetails(std::stringstream& stream) const {
  if (inputsSorted_) {
    stream << "STREAMING ";
  }
  if (!partitionKeys_.empty()) {
    stream << "partition by [";
    addKeys(stream, partitionKeys_);
    stream << "] ";
  }
  if (!sortingKeys_.empty()) {
    stream << "order by [";
    addSortingKeys(stream, sortingKeys_, sortingOrders_);
    stream << "] ";
  }
  const auto numInputColumns = inputType()->size();
  for (size_t i = 0; i < windowFunctions_.size(); ++i) {
    stream << (i > 0 ? ", " : "") << outputType_->nameOf(numInputColumns + i)
           << " := " << windowFunctions_[i].functionCall->toString();
  }
}

CudfAggregationNode::CudfAggregationNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    core::AggregationNode::Step step,
    std::vector<core::FieldAccessTypedExprPtr> groupingKeys,
    const std::vector<std::string>& aggregateNames,
    std::vector<core::AggregationNode::Aggregate> aggregates,
    bool ignoreNullKeys)
    : CudfUnaryPlanNode(
          id,
          source,
          aggregationOutputType(groupingKeys, aggregateNames, aggregates)),
      step_(step),
      groupingKeys_(std::move(groupingKeys)),
      aggregates_(std::move(aggregates)),
      ignoreNullKeys_(ignoreNullKeys) {
  VELOX_USER_CHECK_NOT_NULL(sources_[0], "CudfAggregation must have a source");
}

CudfBatchConcatNode::CudfBatchConcatNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source)
    : CudfUnaryPlanNode(id, source, sourceType("CudfBatchConcat", source)) {}

CudfAssignUniqueIdNode::CudfAssignUniqueIdNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    const std::string& idName,
    int32_t taskUniqueId)
    : CudfUnaryPlanNode(
          id,
          source,
          withAppendedColumn("CudfAssignUniqueId", source, idName, BIGINT())),
      taskUniqueId_(taskUniqueId) {}

CudfMarkDistinctNode::CudfMarkDistinctNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    const std::string& markerName,
    std::vector<core::FieldAccessTypedExprPtr> distinctKeys)
    : CudfUnaryPlanNode(
          id,
          source,
          withAppendedColumn(
              "CudfMarkDistinct",
              source,
              markerName,
              BOOLEAN())),
      distinctKeys_(std::move(distinctKeys)) {
  // The same rule as core::MarkDistinctNode has.
  VELOX_USER_CHECK(
      !distinctKeys_.empty(), "CudfMarkDistinct must specify distinct keys");
  const auto& inputType = sources_[0]->outputType();
  for (const auto& key : distinctKeys_) {
    VELOX_USER_CHECK_NOT_NULL(
        key, "CudfMarkDistinct distinct keys must not be null");
    VELOX_USER_CHECK(
        inputType->containsChild(key->name()),
        "CudfMarkDistinct distinct key not found in the source: {}",
        key->name());
  }
}

CudfEnforceSingleRowNode::CudfEnforceSingleRowNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source)
    : CudfUnaryPlanNode(
          id,
          source,
          sourceType("CudfEnforceSingleRow", source)) {}

CudfGroupIdNode::CudfGroupIdNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    std::vector<std::vector<std::string>> groupingSets,
    std::vector<core::GroupIdNode::GroupingKeyInfo> groupingKeyInfos,
    std::vector<core::FieldAccessTypedExprPtr> aggregationInputs,
    const std::string& groupIdName)
    : CudfUnaryPlanNode(
          id,
          source,
          groupIdOutputType(groupingKeyInfos, aggregationInputs, groupIdName)),
      groupingSets_(std::move(groupingSets)),
      groupingKeyInfos_(std::move(groupingKeyInfos)),
      aggregationInputs_(std::move(aggregationInputs)) {
  VELOX_USER_CHECK_NOT_NULL(sources_[0], "CudfGroupId must have a source");
  VELOX_USER_CHECK_GE(
      groupingSets_.size(),
      2,
      "CudfGroupId must have two or more grouping sets");
}

core::PlanNodePtr CudfFromVeloxNode::withSources(
    std::vector<core::PlanNodePtr> sources) const {
  cudf_velox::detail::checkReplacementSources(*this, sources);
  return std::make_shared<CudfFromVeloxNode>(id(), std::move(sources[0]));
}

core::PlanNodePtr CudfToVeloxNode::withSources(
    std::vector<core::PlanNodePtr> sources) const {
  cudf_velox::detail::checkReplacementSources(*this, sources);
  return std::make_shared<CudfToVeloxNode>(id(), std::move(sources[0]));
}

core::PlanNodePtr CudfHashJoinNode::withSources(
    std::vector<core::PlanNodePtr> sources) const {
  cudf_velox::detail::checkReplacementSources(*this, sources);
  auto copy = std::make_shared<CudfHashJoinNode>(*this);
  copy->sources_ = std::move(sources);
  return copy;
}

core::PlanNodePtr CudfNestedLoopJoinNode::withSources(
    std::vector<core::PlanNodePtr> sources) const {
  cudf_velox::detail::checkReplacementSources(*this, sources);
  auto copy = std::make_shared<CudfNestedLoopJoinNode>(*this);
  copy->sources_ = std::move(sources);
  return copy;
}

CudfLocalMergeNode::CudfLocalMergeNode(
    const core::PlanNodeId& id,
    std::vector<core::PlanNodePtr> sources,
    std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
    std::vector<core::SortOrder> sortingOrders)
    : LocalMergeNode(
          id,
          std::move(sortingKeys),
          std::move(sortingOrders),
          std::move(sources)) {
  VELOX_USER_CHECK(
      !this->sources().empty(), "CudfLocalMerge must have at least one source");
  for (const auto& source : this->sources()) {
    VELOX_USER_CHECK_NOT_NULL(
        source, "CudfLocalMerge sources must not be null");
    VELOX_USER_CHECK_NOT_NULL(
        source->outputType(),
        "CudfLocalMerge sources must have an output type");
  }
  // cuDF merges tables column by column. The names come from the first
  // source, as in the core node.
  const auto& firstType = this->sources()[0]->outputType();
  for (size_t i = 1; i < this->sources().size(); ++i) {
    const auto& sourceType = this->sources()[i]->outputType();
    VELOX_USER_CHECK(
        sourceType->equivalent(*firstType),
        "CudfLocalMerge sources must have the same column types: source {} has {}, source 0 has {}",
        i,
        sourceType->toString(),
        firstType->toString());
  }
  VELOX_USER_CHECK_EQ(
      this->sortingKeys().size(),
      this->sortingOrders().size(),
      "Number of sorting keys and sorting orders in CudfLocalMerge must be the same");
  for (const auto& key : this->sortingKeys()) {
    VELOX_USER_CHECK_NOT_NULL(
        key, "CudfLocalMerge sorting keys must not be null");
  }
}

core::PlanNodePtr CudfLocalMergeNode::withSources(
    std::vector<core::PlanNodePtr> sources) const {
  cudf_velox::detail::checkReplacementSources(*this, sources);
  return std::make_shared<CudfLocalMergeNode>(
      id(), std::move(sources), sortingKeys(), sortingOrders());
}

// static
std::optional<std::string> CudfHashJoinNode::unsupportedReason(
    core::JoinType joinType,
    bool nullAware,
    bool hasFilter) {
  switch (joinType) {
    case core::JoinType::kInner:
    case core::JoinType::kLeft:
    case core::JoinType::kRight:
    case core::JoinType::kFull:
    case core::JoinType::kLeftSemiFilter:
    case core::JoinType::kRightSemiFilter:
    case core::JoinType::kLeftSemiProject:
    case core::JoinType::kAnti:
      break;
    default:
      return fmt::format("HashJoin unsupported join type: {}", joinType);
  }
  // TODO: Implement the NOT IN null handling for an anti join with a filter.
  if (joinType == core::JoinType::kAnti && nullAware && hasFilter) {
    return "HashJoin null-aware anti join with filter not implemented";
  }
  return std::nullopt;
}

CudfHashJoinNode::CudfHashJoinNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr probeSource,
    core::PlanNodePtr buildSource,
    RowTypePtr outputType,
    core::JoinType joinType,
    bool nullAware,
    std::vector<core::FieldAccessTypedExprPtr> leftKeys,
    std::vector<core::FieldAccessTypedExprPtr> rightKeys,
    core::TypedExprPtr filter)
    : CudfPlanNode(id),
      joinType_(joinType),
      nullAware_(nullAware),
      leftKeys_(std::move(leftKeys)),
      rightKeys_(std::move(rightKeys)),
      filter_(std::move(filter)),
      sources_{std::move(probeSource), std::move(buildSource)},
      outputType_(std::move(outputType)) {
  VELOX_USER_CHECK_NOT_NULL(
      sources_[0], "CudfHashJoin must have a probe source");
  VELOX_USER_CHECK_NOT_NULL(
      sources_[1], "CudfHashJoin must have a build source");
  // The same rules as core::AbstractJoinNode::validate() has for its keys.
  VELOX_USER_CHECK(
      !leftKeys_.empty(), "CudfHashJoin must have at least one join key");
  VELOX_USER_CHECK_EQ(
      leftKeys_.size(),
      rightKeys_.size(),
      "CudfHashJoin must have the same number of join keys on the probe and build sides");
  const auto& probeType = sources_[0]->outputType();
  const auto& buildType = sources_[1]->outputType();
  for (size_t i = 0; i < leftKeys_.size(); ++i) {
    const auto& probeKey = leftKeys_[i];
    const auto& buildKey = rightKeys_[i];
    VELOX_USER_CHECK_NOT_NULL(
        probeKey, "CudfHashJoin join keys must not be null");
    VELOX_USER_CHECK_NOT_NULL(
        buildKey, "CudfHashJoin join keys must not be null");
    VELOX_USER_CHECK(
        probeType->containsChild(probeKey->name()),
        "CudfHashJoin probe key not found in the probe source: {}",
        probeKey->name());
    VELOX_USER_CHECK(
        buildType->containsChild(buildKey->name()),
        "CudfHashJoin build key not found in the build source: {}",
        buildKey->name());
    VELOX_USER_CHECK(
        probeKey->type()->kind() == buildKey->type()->kind(),
        "CudfHashJoin join key types on the probe and build sides must match: {} is {}, {} is {}",
        probeKey->name(),
        probeKey->type()->toString(),
        buildKey->name(),
        buildKey->type()->toString());
  }
  // The same rules as the core::HashJoinNode constructor has for a null-aware
  // join. CudfHashJoinProbe implements the null handling for one key.
  if (nullAware_) {
    VELOX_USER_CHECK(
        core::isNullAwareSupported(joinType_),
        "CudfHashJoin null-aware flag is supported only for semi project and anti joins: {}",
        joinType_);
    VELOX_USER_CHECK_EQ(
        leftKeys_.size(),
        1,
        "CudfHashJoin null-aware joins allow only one join key");
  }
  const auto unsupported =
      unsupportedReason(joinType_, nullAware_, filter_ != nullptr);
  VELOX_USER_CHECK(!unsupported.has_value(), "{}", unsupported.value_or(""));
  // The sides that core::AbstractJoinNode::validate() lets a join of this
  // type output.
  const bool keepsProbeColumns = !core::isRightSemiFilterJoin(joinType_) &&
      !core::isRightSemiProjectJoin(joinType_) &&
      !core::isRightAntiJoin(joinType_);
  const bool keepsBuildColumns = !core::isLeftSemiFilterJoin(joinType_) &&
      !core::isLeftSemiProjectJoin(joinType_) && !core::isAntiJoin(joinType_) &&
      !core::isCountingJoin(joinType_);
  checkJoinOutputType(
      "CudfHashJoin",
      joinType_,
      probeType,
      buildType,
      outputType_,
      keepsProbeColumns,
      keepsBuildColumns);
}

// static
std::optional<std::string> CudfNestedLoopJoinNode::unsupportedReason(
    core::JoinType joinType,
    const RowTypePtr& buildType,
    const RowTypePtr& outputType) {
  switch (joinType) {
    case core::JoinType::kInner:
    case core::JoinType::kLeft:
    case core::JoinType::kRight:
    case core::JoinType::kFull:
    case core::JoinType::kLeftSemiProject:
      break;
    default:
      return fmt::format("NestedLoopJoin unsupported join type: {}", joinType);
  }
  // CudfNestedLoopJoinProbe fills only the probe columns and the match
  // column of a left semi project join.
  if (core::isLeftSemiProjectJoin(joinType)) {
    for (uint32_t i = 0; i + 1 < outputType->size(); ++i) {
      if (buildType->containsChild(outputType->nameOf(i))) {
        return fmt::format(
            "NestedLoopJoin left semi project join cannot output build columns: {}",
            outputType->nameOf(i));
      }
    }
  }
  return std::nullopt;
}

CudfNestedLoopJoinNode::CudfNestedLoopJoinNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr probeSource,
    core::PlanNodePtr buildSource,
    RowTypePtr outputType,
    core::JoinType joinType,
    core::TypedExprPtr joinCondition)
    : CudfPlanNode(id),
      joinType_(joinType),
      joinCondition_(std::move(joinCondition)),
      sources_{std::move(probeSource), std::move(buildSource)},
      outputType_(std::move(outputType)) {
  VELOX_USER_CHECK_NOT_NULL(
      sources_[0], "CudfNestedLoopJoin must have a probe source");
  VELOX_USER_CHECK_NOT_NULL(
      sources_[1], "CudfNestedLoopJoin must have a build source");
  VELOX_USER_CHECK_NOT_NULL(
      outputType_, "CudfNestedLoopJoin must have an output type");
  const auto unsupported =
      unsupportedReason(joinType_, sources_[1]->outputType(), outputType_);
  VELOX_USER_CHECK(!unsupported.has_value(), "{}", unsupported.value_or(""));
  checkJoinOutputType(
      "CudfNestedLoopJoin",
      joinType_,
      sources_[0]->outputType(),
      sources_[1]->outputType(),
      outputType_,
      /*keepsProbeColumns=*/true,
      /*keepsBuildColumns=*/true);
}

CudfOrderByNode::CudfOrderByNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
    std::vector<core::SortOrder> sortingOrders,
    bool isPartial)
    : CudfUnaryPlanNode(id, source, sourceType("CudfOrderBy", source)),
      sortingKeys_(std::move(sortingKeys)),
      sortingOrders_(std::move(sortingOrders)),
      isPartial_(isPartial) {
  checkSortingKeys("CudfOrderBy", sortingKeys_, sortingOrders_);
}

CudfRowNumberNode::CudfRowNumberNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    std::vector<core::FieldAccessTypedExprPtr> partitionKeys,
    const std::optional<std::string>& rowNumberColumnName,
    std::optional<int32_t> limit)
    : CudfUnaryPlanNode(
          id,
          source,
          withAppendedColumn(
              "CudfRowNumber",
              source,
              rowNumberColumnName,
              BIGINT())),
      partitionKeys_(std::move(partitionKeys)),
      limit_(limit) {
  for (const auto& key : partitionKeys_) {
    VELOX_USER_CHECK_NOT_NULL(key, "CudfRowNumber keys must not be null");
  }
}

CudfLimitNode::CudfLimitNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    int64_t offset,
    int64_t count,
    bool isPartial)
    : CudfUnaryPlanNode(id, source, sourceType("CudfLimit", source)),
      offset_(offset),
      count_(count),
      isPartial_(isPartial) {
  // CudfLimit neither takes input nor finishes when there is nothing to keep.
  VELOX_USER_CHECK_GT(
      count_,
      0,
      "CudfLimit must specify greater than zero number of rows to keep");
}

CudfTopNNode::CudfTopNNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
    std::vector<core::SortOrder> sortingOrders,
    int64_t count,
    bool isPartial)
    : CudfUnaryPlanNode(id, source, sourceType("CudfTopN", source)),
      sortingKeys_(std::move(sortingKeys)),
      sortingOrders_(std::move(sortingOrders)),
      count_(count),
      isPartial_(isPartial) {
  checkSortingKeys("CudfTopN", sortingKeys_, sortingOrders_);
  VELOX_USER_CHECK_GT(
      count_,
      0,
      "CudfTopN must specify greater than zero number of rows to keep");
}

// static
std::optional<std::string> CudfTopNRowNumberNode::unsupportedReason(
    core::TopNRowNumberNode::RankFunction rankFunction,
    const std::vector<core::FieldAccessTypedExprPtr>& partitionKeys,
    const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys) {
  const auto supportsKeys = [](const auto& keys, bool sortingKey) {
    return std::all_of(keys.begin(), keys.end(), [&](const auto& key) {
      return supportsRankKey(key->type(), sortingKey);
    });
  };
  bool supported{false};
  switch (rankFunction) {
    case core::TopNRowNumberNode::RankFunction::kRowNumber:
      supported = true;
      break;
    case core::TopNRowNumberNode::RankFunction::kRank:
    case core::TopNRowNumberNode::RankFunction::kDenseRank:
      supported = supportsKeys(partitionKeys, /*sortingKey=*/false) &&
          supportsKeys(sortingKeys, /*sortingKey=*/true);
      break;
    default:
      break;
  }
  if (!supported) {
    return "TopNRowNumber ranking function or key types are not supported by cuDF";
  }
  return std::nullopt;
}

CudfTopNRowNumberNode::CudfTopNRowNumberNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    core::TopNRowNumberNode::RankFunction rankFunction,
    std::vector<core::FieldAccessTypedExprPtr> partitionKeys,
    std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
    std::vector<core::SortOrder> sortingOrders,
    int32_t limit,
    const std::optional<std::string>& rowNumberColumnName)
    : CudfUnaryPlanNode(
          id,
          source,
          withAppendedColumn(
              "CudfTopNRowNumber",
              source,
              rowNumberColumnName,
              BIGINT())),
      rankFunction_(rankFunction),
      partitionKeys_(std::move(partitionKeys)),
      sortingKeys_(std::move(sortingKeys)),
      sortingOrders_(std::move(sortingOrders)),
      limit_(limit),
      generateRowNumber_(rowNumberColumnName.has_value()) {
  VELOX_USER_CHECK_GT(
      limit_,
      0,
      "CudfTopNRowNumber must specify greater than zero number of rows to keep");
  VELOX_USER_CHECK(
      !sortingKeys_.empty(), "CudfTopNRowNumber must specify sorting keys");
  VELOX_USER_CHECK_EQ(
      sortingKeys_.size(),
      sortingOrders_.size(),
      "Number of sorting keys and sorting orders in CudfTopNRowNumber must be the same");
  // The same rules as core::TopNRowNumberNode has. CudfTopNRowNumber merges
  // batches on the partition keys followed by the sorting keys, so a column
  // in both would be a key twice.
  std::unordered_set<std::string> keyNames;
  for (const auto& key : partitionKeys_) {
    VELOX_USER_CHECK_NOT_NULL(key, "CudfTopNRowNumber keys must not be null");
    VELOX_USER_CHECK(
        keyNames.insert(key->name()).second,
        "CudfTopNRowNumber partition keys must be unique. Found duplicate key: {}",
        key->name());
  }
  for (const auto& key : sortingKeys_) {
    VELOX_USER_CHECK_NOT_NULL(key, "CudfTopNRowNumber keys must not be null");
    VELOX_USER_CHECK(
        keyNames.insert(key->name()).second,
        "CudfTopNRowNumber sorting keys must be unique and not overlap with partition keys. Found duplicate key: {}",
        key->name());
  }
  const auto unsupported =
      unsupportedReason(rankFunction_, partitionKeys_, sortingKeys_);
  VELOX_USER_CHECK(!unsupported.has_value(), "{}", unsupported.value_or(""));
}

CudfWindowNode::CudfWindowNode(
    const core::PlanNodeId& id,
    core::PlanNodePtr source,
    std::vector<core::FieldAccessTypedExprPtr> partitionKeys,
    std::vector<core::FieldAccessTypedExprPtr> sortingKeys,
    std::vector<core::SortOrder> sortingOrders,
    const std::vector<std::string>& windowColumnNames,
    std::vector<core::WindowNode::Function> windowFunctions,
    bool inputsSorted)
    : CudfUnaryPlanNode(
          id,
          source,
          windowOutputType(source, windowColumnNames, windowFunctions)),
      partitionKeys_(std::move(partitionKeys)),
      sortingKeys_(std::move(sortingKeys)),
      sortingOrders_(std::move(sortingOrders)),
      windowFunctions_(std::move(windowFunctions)),
      inputsSorted_(inputsSorted) {
  for (const auto& key : partitionKeys_) {
    VELOX_USER_CHECK_NOT_NULL(
        key, "CudfWindow partition keys must not be null");
  }
  for (const auto& key : sortingKeys_) {
    VELOX_USER_CHECK_NOT_NULL(key, "CudfWindow sorting keys must not be null");
  }
  const auto unsupported = unsupportedReason(
      inputType(),
      partitionKeys_,
      sortingKeys_,
      sortingOrders_,
      windowFunctions_);
  VELOX_USER_CHECK(!unsupported.has_value(), "{}", unsupported.value_or(""));
}

// static
std::optional<std::string> CudfLocalPartitionNode::unsupportedReason(
    const core::LocalPartitionNode& node) {
  if (node.scaleWriter()) {
    return "LocalPartition scale writer is unsupported by cuDF";
  }
  const auto& spec = node.partitionFunctionSpec();
  if (dynamic_cast<const exec::HashPartitionFunctionSpec*>(&spec) != nullptr ||
      dynamic_cast<const exec::RoundRobinPartitionFunctionSpec*>(&spec) !=
          nullptr ||
      dynamic_cast<const core::GatherPartitionFunctionSpec*>(&spec) !=
          nullptr ||
      spec.toString().find("ROUND ROBIN ROW") != std::string::npos) {
    return std::nullopt;
  }
  return fmt::format(
      "LocalPartition partition spec is unsupported by cuDF: {}",
      spec.toString());
}

void CudfLocalPartitionNode::checkSupported() const {
  const auto unsupported = unsupportedReason(*this);
  VELOX_USER_CHECK(!unsupported.has_value(), "{}", unsupported.value_or(""));
}

// static
std::shared_ptr<const CudfLocalPartitionNode> CudfLocalPartitionNode::create(
    const core::LocalPartitionNode& node,
    std::vector<core::PlanNodePtr> sources) {
  // The core node hands out its partition function only by reference, so the
  // Builder is the one way to copy it.
  auto rebuilt = core::LocalPartitionNode::Builder(node)
                     .sources(std::move(sources))
                     .build();
  return std::shared_ptr<const CudfLocalPartitionNode>(
      new CudfLocalPartitionNode(*rebuilt));
}

core::PlanNodePtr CudfLocalPartitionNode::withSources(
    std::vector<core::PlanNodePtr> sources) const {
  cudf_velox::detail::checkReplacementSources(*this, sources);
  return create(*this, std::move(sources));
}

namespace detail {

void checkReplacementSources(
    const core::PlanNode& node,
    const std::vector<core::PlanNodePtr>& sources) {
  VELOX_USER_CHECK_EQ(
      sources.size(),
      node.sources().size(),
      "Rebuilding a plan node must keep its number of sources: {} ({})",
      node.name(),
      node.id());
  for (size_t i = 0; i < sources.size(); ++i) {
    VELOX_USER_CHECK_NOT_NULL(
        sources[i],
        "Rebuilding a plan node must not use a null source: {} ({})",
        node.name(),
        node.id());
    VELOX_USER_CHECK(
        *sources[i]->outputType() == *node.sources()[i]->outputType(),
        "Rebuilding a plan node must keep the type of each source: {} ({}), source {} is {}, new source has {}",
        node.name(),
        node.id(),
        i,
        node.sources()[i]->outputType()->toString(),
        sources[i]->outputType()->toString());
  }
}

std::optional<std::string> unsupportedReasonForSession(
    const core::PlanNodePtr& node,
    const core::QueryCtx& queryCtx) {
  const auto* cudfNode = dynamic_cast<const CudfPlanNode*>(node.get());
  std::vector<core::TypedExprPtr> keys;
  if (cudfNode != nullptr) {
    keys = cudfNode->comparisonKeys();
  } else if (
      const auto* merge = dynamic_cast<const CudfLocalMergeNode*>(node.get())) {
    keys = toComparisonKeys(merge->sortingKeys(), {});
  }
  // Only a key that is not a column, such as a join filter, has constants to
  // fold.
  std::optional<FoldingContext> folding;
  for (const auto& key : keys) {
    auto checked = key;
    if (!key->isFieldAccessKind()) {
      if (!folding.has_value()) {
        folding.emplace(queryCtx);
      }
      checked = expression::optimize(key, folding->queryCtx(), folding->pool());
    }
    if (const auto found = findCustomComparison(checked)) {
      return fmt::format(
          "Key needs custom comparison, which cuDF does not implement: {} of type {}",
          found->toString(),
          found->type()->toString());
    }
  }
  if (cudfNode != nullptr) {
    return cudfNode->unsupportedReasonForSession(queryCtx);
  }
  return std::nullopt;
}

std::optional<CudfPlanNodeTraits> customCudfPlanNodeTraits(
    const core::PlanNodePtr& node,
    const core::QueryCtx& queryCtx) {
  std::optional<CudfPlanNodeTraits> traits;
  if (auto* cudfNode = dynamic_cast<const CudfPlanNode*>(node.get())) {
    traits = cudfNode->cudfTraits();
  } else if (
      dynamic_cast<const CudfLocalPartitionNode*>(node.get()) ||
      dynamic_cast<const CudfLocalMergeNode*>(node.get())) {
    traits = deviceTraits(node->sources().size());
  } else if (auto descriptor = findDescriptor(*node)) {
    traits = descriptor->traits(*node, queryCtx);
  }
  if (traits.has_value()) {
    checkInputContract(*traits, *node);
  }
  return traits;
}

VectorRepresentation transportRepresentation(std::string_view transport) {
  return transport == core::TransportKind::kUcx ? VectorRepresentation::kCudf
                                                : VectorRepresentation::kVelox;
}

namespace {

// Returns the traits of a core plan node that declares none: a GPU table scan
// and a UCX exchange produce cuDF vectors, a UCX partitioned output takes
// them, and any other node takes and produces Velox vectors.
CudfPlanNodeTraits coreNodeTraits(
    const core::PlanNodePtr& node,
    const core::QueryCtx& queryCtx) {
  if (auto* scan = dynamic_cast<const core::TableScanNode*>(node.get());
      scan && isGpuTableScan(*scan, queryCtx, /*reason=*/nullptr)) {
    return deviceTraits(0);
  }
  if (auto* exchange = dynamic_cast<const core::ExchangeNode*>(node.get());
      exchange &&
      transportRepresentation(exchange->transportKind()) ==
          VectorRepresentation::kCudf) {
    VELOX_USER_CHECK(
        !node->is<core::MergeExchangeNode>(),
        "UCX merge exchange requires an explicit Exchange and CudfOrderBy");
    return deviceTraits(0);
  }
  if (auto* output =
          dynamic_cast<const core::PartitionedOutputNode*>(node.get())) {
    return {{transportRepresentation(output->transportKind())}, {}};
  }
  return {
      std::vector<VectorRepresentation>(
          node->sources().size(), VectorRepresentation::kVelox),
      VectorRepresentation::kVelox};
}

// Returns the traits of 'node': the ones it declares, or else the ones of its
// core class. A subclass of a core node can have other sources than the core
// class, so the traits of a core class are checked against the node too.
CudfPlanNodeTraits cudfPlanNodeTraits(
    const core::PlanNodePtr& node,
    const core::QueryCtx& queryCtx) {
  if (auto traits = customCudfPlanNodeTraits(node, queryCtx)) {
    return *traits;
  }
  auto traits = coreNodeTraits(node, queryCtx);
  checkInputContract(traits, *node);
  return traits;
}

} // namespace

core::PlanNodePtr rebuildCustomCudfPlanNode(
    const core::PlanNodePtr& node,
    std::vector<core::PlanNodePtr> sources) {
  if (sources == node->sources()) {
    return node;
  }
  checkReplacementSources(*node, sources);
  core::PlanNodePtr rebuilt;
  if (auto* cudfNode = dynamic_cast<const CudfPlanNode*>(node.get())) {
    rebuilt = cudfNode->withSources(sources);
  } else if (
      auto* partition =
          dynamic_cast<const CudfLocalPartitionNode*>(node.get())) {
    rebuilt = partition->withSources(sources);
  } else if (
      auto* merge = dynamic_cast<const CudfLocalMergeNode*>(node.get())) {
    rebuilt = merge->withSources(sources);
  } else if (auto descriptor = findDescriptor(*node)) {
    rebuilt = descriptor->withSources(node, sources);
  }
  VELOX_USER_CHECK_NOT_NULL(
      rebuilt,
      "No rebuilding support for plan node {} ({})",
      node->name(),
      node->id());
  VELOX_USER_CHECK_EQ(
      rebuilt->id(),
      node->id(),
      "Rebuilding a plan node must preserve its ID: {}",
      node->name());
  VELOX_USER_CHECK(
      typeid(*rebuilt) == typeid(*node),
      "Rebuilding a plan node must preserve its dynamic type: {} ({})",
      node->name(),
      node->id());
  VELOX_USER_CHECK(
      rebuilt->sources() == sources,
      "Rebuilding a plan node must install the rewritten sources: {} ({})",
      node->name(),
      node->id());
  VELOX_USER_CHECK(
      *rebuilt->outputType() == *node->outputType(),
      "Rebuilding a plan node must preserve its output schema: {} ({})",
      node->name(),
      node->id());
  return rebuilt;
}
} // namespace detail

void validateCudfPlan(
    const core::PlanNodePtr& plan,
    const core::QueryCtx& queryCtx,
    VectorRepresentation taskOutput) {
  VELOX_USER_CHECK_NOT_NULL(plan, "cuDF plan to validate must not be null");
  using Output = std::optional<VectorRepresentation>;
  std::unordered_set<core::PlanNodeId> ids;
  std::function<Output(const core::PlanNodePtr&)> visit =
      [&](const core::PlanNodePtr& node) -> Output {
    VELOX_USER_CHECK(
        ids.insert(node->id()).second,
        "Duplicate plan node ID: {}",
        node->id());
    // A fixed point runs its initial, body and convergence plans as subtasks.
    // They are not sources of the node, so nothing here checks them.
    VELOX_USER_CHECK(
        !node->is<core::FixedPointNode>(),
        "FixedPoint is not supported in a cuDF plan: {}",
        node->id());
    const auto traits = cudf_velox::detail::cudfPlanNodeTraits(node, queryCtx);
    for (size_t i = 0; i < traits.inputs.size(); ++i) {
      const auto& source = node->sources()[i];
      if (isIndexLookupSource(*node, i)) {
        // The join reads only the table handle of this scan, so the scan runs
        // on neither the CPU nor the GPU and has no representation to check.
        VELOX_USER_CHECK(
            ids.insert(source->id()).second,
            "Duplicate plan node ID: {}",
            source->id());
        continue;
      }
      auto output = visit(source);
      VELOX_USER_CHECK(
          output.has_value(), "A terminal sink cannot feed another node");
      const auto need = traits.inputs[i];
      VELOX_USER_CHECK(
          need == *output,
          "Vector representation mismatch: source {} of {} ({}), node takes {} vectors, source produces {} vectors",
          i,
          node->name(),
          node->id(),
          need == VectorRepresentation::kCudf ? "cuDF" : "Velox",
          *output == VectorRepresentation::kCudf ? "cuDF" : "Velox");
    }
    if (dynamic_cast<const CudfFromVeloxNode*>(node.get()) ||
        dynamic_cast<const CudfToVeloxNode*>(node.get())) {
      VELOX_USER_CHECK(
          isTypeSupportedByCudf(node->sources()[0]->outputType()),
          "Unsupported cuDF conversion type: plan node {}, type {}",
          node->id(),
          node->sources()[0]->outputType()->toString());
    }
    if (auto reason =
            cudf_velox::detail::unsupportedReasonForSession(node, queryCtx)) {
      VELOX_USER_FAIL(
          "cuDF cannot run plan node: {} ({}): {}",
          node->name(),
          node->id(),
          *reason);
    }
    return traits.output;
  };
  const auto output = visit(plan);
  VELOX_USER_CHECK(
      !output || *output == taskOutput,
      "Plan output does not match the requested task representation: task takes {} vectors, plan produces {} vectors",
      taskOutput == VectorRepresentation::kCudf ? "cuDF" : "Velox",
      taskOutput == VectorRepresentation::kCudf ? "Velox" : "cuDF");
}
} // namespace facebook::velox::cudf_velox
