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
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/PartitionedBufferedState.h"
#include "velox/experimental/cudf/exec/Utilities.h"

#include "velox/common/base/XxHashInline.h"
#include "velox/exec/HashAggregationStatNames.h"
#include "velox/exec/OperatorStats.h"

#include <cudf/copying.hpp>
#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <iterator>
#include <limits>

namespace facebook::velox::cudf_velox {

std::pair<std::unique_ptr<cudf::table>, std::vector<cudf::size_type>>
partitionByHashRouting(
    cudf::table_view input,
    const HashRouting& routing,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_GE(routing.numTargets(), 1);
  VELOX_CHECK_GE(routing.bucketBounds.front(), 0);
  VELOX_CHECK_LE(routing.bucketBounds.back(), routing.numBuckets);

  // cuDF hashes a LIST or STRUCT row in one of two ways and picks the way by
  // whether any hashed column of the batch has a null
  // (https://github.com/NVIDIA/cudf/issues/11283). A nested key would be in
  // different buckets from one batch to the next.
  for (auto keyIndex : routing.keyIndices) {
    VELOX_NYI_CHECK(
        !cudf::is_nested(input.column(keyIndex).type()),
        "Aggregation state with ARRAY or ROW keys cannot be split into hash "
        "partitions, because cuDF hashes a nested key differently when its "
        "batch has nulls (https://github.com/NVIDIA/cudf/issues/11283). Raise "
        "the partition limits so that the state fits in one partition. Key "
        "column: {}",
        keyIndex);
  }

  // One pass groups the rows by bucket. A target is a range of buckets, so
  // its rows are contiguous in the result.
  // TODO: cudf::hash_partition_indices() (cudf#20891) returns the row indices
  // grouped by bucket instead of the reordered table. With it the rows of one
  // target at a time could be gathered here.
  // TODO: Gather the rows of every target into a table of its own in one
  // pass, once libcudf can do that. The targets would then share no table,
  // and a state would not have to copy the rows that it keeps of a slice.
  auto [partitioned, bucketOffsets] = cudf::hash_partition(
      input,
      routing.keyIndices,
      routing.numBuckets,
      cudf::hash_id::HASH_MURMUR3,
      routing.seed,
      stream,
      withTempMr(mr));
  VELOX_CHECK_EQ(bucketOffsets.size(), routing.numBuckets + 1);

  std::vector<cudf::size_type> offsets;
  offsets.reserve(routing.bucketBounds.size());
  for (auto bucket : routing.bucketBounds) {
    offsets.push_back(bucketOffsets[bucket]);
  }
  VELOX_CHECK_EQ(
      offsets.front(), 0, "Rows below the first bucket of the routing");
  VELOX_CHECK_EQ(
      offsets.back(),
      input.num_rows(),
      "Rows above the last bucket of the routing");
  return {std::move(partitioned), std::move(offsets)};
}

std::vector<InputChunk> routeChunkByHash(
    const InputChunk& input,
    const HashRouting& routing,
    rmm::device_async_resource_ref mr) {
  std::vector<InputChunk> chunks(routing.numTargets());
  if (input.empty()) {
    return chunks;
  }

  auto [partitioned, offsets] =
      partitionByHashRouting(input.view, routing, input.stream, mr);
  const std::shared_ptr<const cudf::table> table{std::move(partitioned)};
  // cudf::split() takes the offsets between the parts only.
  const std::vector<cudf::size_type> splits(
      offsets.begin() + 1, offsets.end() - 1);
  auto views = cudf::split(table->view(), splits, input.stream);
  VELOX_CHECK_EQ(views.size(), chunks.size());
  const auto bytesPerRow =
      static_cast<double>(table->alloc_size()) / input.size();
  for (size_t i = 0; i < chunks.size(); ++i) {
    if (views[i].num_rows() > 0) {
      auto& chunk = chunks[i];
      chunk.view = views[i];
      chunk.stream = input.stream;
      chunk.flatSize = static_cast<uint64_t>(bytesPerRow * views[i].num_rows());
      chunk.table = table;
    }
  }
  return chunks;
}

InputChunk makeOwnedChunk(CudfVectorPtr vector) {
  InputChunk chunk;
  chunk.view = vector->getTableView();
  chunk.stream = vector->stream();
  chunk.flatSize = vector->estimateFlatSize();
  chunk.vector = std::move(vector);
  return chunk;
}

InputChunk makeBorrowedChunk(
    CudfVectorPtr owner,
    cudf::table_view view,
    cuda::stream_ref stream) {
  InputChunk chunk;
  chunk.view = view;
  chunk.stream = stream;
  chunk.flatSize = owner->estimateFlatSize();
  chunk.borrowedFrom = std::move(owner);
  return chunk;
}

InputChunk makeTableChunk(
    std::unique_ptr<cudf::table> table,
    cuda::stream_ref stream) {
  InputChunk chunk;
  chunk.view = table->view();
  chunk.stream = stream;
  chunk.flatSize = table->alloc_size();
  chunk.table = std::move(table);
  return chunk;
}

CudfVectorPtr
releaseChunk(InputChunk chunk, memory::MemoryPool* pool, const TypePtr& type) {
  if (chunk.empty()) {
    return nullptr;
  }
  if (chunk.vector) {
    return std::move(chunk.vector);
  }
  auto copy = std::make_unique<cudf::table>(
      chunk.view, chunk.stream, withTempMr(get_output_mr()));
  const auto numRows = copy->num_rows();
  return std::make_shared<CudfVector>(
      pool, type, numRows, std::move(copy), chunk.stream);
}

namespace {

bool hasByteLimit(const PartitionedBufferedState::Options& options) {
  return options.maxBytesPerLeaf != PartitionedBufferedState::kNoByteLimit;
}

// True if 'state' would pass 1 / 'divisor' of the row limit or of the byte
// limit with 'input' added.
bool wouldPassLimits(
    const PartitionedBufferedState::Options& options,
    const BufferedState& state,
    const InputChunk& input,
    size_t divisor) {
  if (state.numRows() + input.size() > options.maxRowsPerLeaf / divisor) {
    return true;
  }
  return hasByteLimit(options) &&
      state.flatSizeWith(input) > options.maxBytesPerLeaf / divisor;
}

// True if 'state' is past the row limit or the byte limit.
bool pastLimits(
    const PartitionedBufferedState::Options& options,
    const BufferedState& state) {
  return state.numRows() > options.maxRowsPerLeaf ||
      (hasByteLimit(options) && state.flatSize() > options.maxBytesPerLeaf);
}

} // namespace

// static
uint32_t PartitionedBufferedState::hashSeedFor(std::string_view planNodeId) {
  return XXH32(planNodeId.data(), planNodeId.size(), kDefaultHashSeed);
}

// static
PartitionedBufferedState::Router PartitionedBufferedState::hashRouter() {
  return [](const InputChunk& input, const HashRouting& routing) {
    return routeChunkByHash(input, routing, get_temp_mr());
  };
}

PartitionedBufferedState::PartitionedBufferedState(
    BufferedStateFactory* factory,
    std::vector<cudf::size_type> keyIndices,
    Router router,
    const Options& options)
    : factory_(factory), router_(std::move(router)), options_(options) {
  VELOX_CHECK_NOT_NULL(factory_);
  VELOX_CHECK_NOT_NULL(router_);
  VELOX_CHECK_GT(options_.maxRowsPerLeaf, 0);
  VELOX_CHECK_LE(options_.maxRowsPerLeaf, options_.hardMaxRowsPerLeaf);
  VELOX_CHECK_GT(options_.maxBytesPerLeaf, 0);
  VELOX_CHECK_GE(options_.numBuckets, 2);
  routing_.keyIndices = std::move(keyIndices);
  routing_.seed = options_.hashSeed;
  routing_.numBuckets = options_.numBuckets;
  // One leaf holds every bucket.
  routing_.bucketBounds = {0, options_.numBuckets};
  leaves_.emplace_back();
}

void PartitionedBufferedState::addInput(InputChunk input) {
  if (input.empty()) {
    return;
  }
  nextLeafToDrain_ = 0;
  routedTables_.clear();

  if (leaves_.size() == 1) {
    insert(0, std::move(input), true);
  } else {
    // One hash partitioning pass takes the batch to its leaves, however often
    // they have been split.
    auto chunks = route(input, routing_);
    input = InputChunk{};
    // A leaf that splits puts its children in its place, which moves the
    // leaves after it. Going backwards keeps the leaves that still wait for
    // their chunk where they were.
    for (auto i = chunks.size(); i-- > 0;) {
      insert(i, std::move(chunks[i]), true);
    }
  }

  // The memory of a batch must not stay allocated for the one leaf that only
  // buffers a few of its rows.
  for (const auto& table : routedTables_) {
    VELOX_CHECK(
        table.expired(), "A buffered state kept a slice of a routed table");
  }
  routedTables_.clear();
}

CudfVectorPtr PartitionedBufferedState::drainNextOutput() {
  while (nextLeafToDrain_ < leaves_.size()) {
    auto state = std::move(leaves_[nextLeafToDrain_++]);
    if (!state) {
      continue;
    }
    if (auto output = state->finalize()) {
      return output;
    }
  }
  return nullptr;
}

bool PartitionedBufferedState::empty() const {
  return std::none_of(leaves_.begin(), leaves_.end(), [](const auto& state) {
    return state != nullptr;
  });
}

void PartitionedBufferedState::insert(
    size_t leafIndex,
    InputChunk input,
    bool divideFirst) {
  if (input.empty()) {
    return;
  }

  // If the leaf is empty, initialize it with the input, unless the state that
  // makes could be past a limit. Then divide the input first.
  if (!leaves_[leafIndex]) {
    if (divideFirst && newStateCouldPassLimits(leafIndex, input)) {
      splitLeaf(leafIndex, std::move(input));
      return;
    }
    leaves_[leafIndex] = factory_->create(std::move(input));
    ensureLeafWithinLimits(leafIndex);
    return;
  }

  // If the leaf is not empty, check if the input can be added to it. If not,
  // split the leaf and the input together.
  auto& state = *leaves_[leafIndex];
  if (wouldPassLimits(options_, state, input, 1)) {
    // Merging the rows that the leaf only buffers may make room for the
    // input. The leaf is kept only if the input then fits in half of each
    // limit, so that the cost of merging is spread over at least that much
    // input.
    if (!state.compact() || wouldPassLimits(options_, state, input, 2)) {
      splitLeaf(leafIndex, std::move(input));
      return;
    }
  }

  state.add(std::move(input));
  ensureLeafWithinLimits(leafIndex);
}

void PartitionedBufferedState::splitLeaf(size_t leafIndex, InputChunk input) {
  const bool hasState = leaves_[leafIndex] != nullptr;
  // An empty leaf is only divided together with its first input.
  if (!hasState) {
    VELOX_CHECK(!input.empty());
  }

  const auto bucketBegin = routing_.bucketBounds[leafIndex];
  const auto bucketEnd = routing_.bucketBounds[leafIndex + 1];
  const auto numLeafBuckets = static_cast<size_t>(bucketEnd - bucketBegin);
  const auto totalRows =
      (hasState ? leaves_[leafIndex]->numRows() : 0) + input.size();

  if (numLeafBuckets == 1) {
    // A single bucket cannot be divided, so the leaf takes the input for as
    // long as that keeps it within the hard limit.
    VELOX_CHECK(hasState);
    // How many keys land in one bucket depends on the data, so going past the
    // limit is not an internal error.
    VELOX_USER_CHECK_LE(
        totalRows,
        options_.hardMaxRowsPerLeaf,
        "Cannot partition buffered state any further: the distinct keys of "
        "one hash bucket and the rows being added exceed the row limit of a "
        "partition. Number of hash buckets: {}",
        routing_.numBuckets);
    if (!input.empty()) {
      leaves_[leafIndex]->add(std::move(input));
    }
    return;
  }

  // Divide the leaf's buckets into as many equal parts as bring it within
  // the limits if its rows are spread evenly over them.
  auto requiredChildren =
      (totalRows + options_.maxRowsPerLeaf - 1) / options_.maxRowsPerLeaf;
  if (hasByteLimit(options_)) {
    const auto totalBytes = hasState
        ? leaves_[leafIndex]->flatSizeWith(input)
        : factory_->newStateSizeUpperBound(input)->bytes;
    requiredChildren = std::max<size_t>(
        requiredChildren,
        totalBytes / options_.maxBytesPerLeaf +
            (totalBytes % options_.maxBytesPerLeaf != 0));
  }
  const auto numChildren =
      std::max<size_t>(2, std::min(requiredChildren, numLeafBuckets));

  auto split = routing_;
  split.bucketBounds.clear();
  split.bucketBounds.reserve(numChildren + 1);
  for (size_t child = 0; child <= numChildren; ++child) {
    split.bucketBounds.push_back(
        bucketBegin +
        static_cast<int32_t>(numLeafBuckets * child / numChildren));
  }

  std::vector<std::unique_ptr<BufferedState>> children(numChildren);
  if (hasState) {
    auto rows = leaves_[leafIndex]->takeRows();
    leaves_[leafIndex].reset();
    auto parts = route(rows, split);
    // The parts are a copy of the rows.
    rows = InputChunk{};
    for (size_t child = 0; child < numChildren; ++child) {
      if (!parts[child].empty()) {
        children[child] = factory_->restore(std::move(parts[child]));
      }
    }
  }

  auto incoming = route(input, split);
  // If the first input of an empty leaf stays together, dividing it again
  // would most likely keep it together down to a single bucket, as when its
  // rows share one key. The leaf keeps its bucket range and takes the input
  // whole. It is checked against the limits once it knows its keys.
  if (!hasState &&
      std::any_of(
          incoming.begin(), incoming.end(), [&](const InputChunk& part) {
            return part.size() == input.size();
          })) {
    incoming.clear();
    insert(leafIndex, std::move(input), false);
    return;
  }
  input = InputChunk{};

  // The children take the place of the leaf, in bucket order.
  leaves_.erase(leaves_.begin() + leafIndex);
  leaves_.insert(
      leaves_.begin() + leafIndex,
      std::make_move_iterator(children.begin()),
      std::make_move_iterator(children.end()));
  routing_.bucketBounds.insert(
      routing_.bucketBounds.begin() + leafIndex + 1,
      split.bucketBounds.begin() + 1,
      split.bucketBounds.end() - 1);

  // A child that is still over the limit, as when all rows landed in it, is
  // split again. That moves the children after it, so go backwards.
  for (auto child = numChildren; child-- > 0;) {
    const auto childIndex = leafIndex + child;
    // insert() splits the child again if it does not fit together with its
    // share of the input, so the child is only checked here when it gets no
    // input.
    if (!incoming[child].empty()) {
      insert(childIndex, std::move(incoming[child]), true);
    } else {
      ensureLeafWithinLimits(childIndex);
    }
  }
}

void PartitionedBufferedState::ensureLeafWithinLimits(size_t leafIndex) {
  auto* state = leaves_[leafIndex].get();
  if (state == nullptr || !pastLimits(options_, *state)) {
    return;
  }
  if (state->compact() && !pastLimits(options_, *state)) {
    return;
  }
  splitLeaf(leafIndex, InputChunk{});
}

bool PartitionedBufferedState::newStateCouldPassLimits(
    size_t leafIndex,
    const InputChunk& input) const {
  if (routing_.bucketBounds[leafIndex + 1] - routing_.bucketBounds[leafIndex] ==
      1) {
    return false;
  }
  const auto bound = factory_->newStateSizeUpperBound(input);
  if (!bound.has_value()) {
    return false;
  }
  return bound->rows > options_.maxRowsPerLeaf ||
      (hasByteLimit(options_) && bound->bytes > options_.maxBytesPerLeaf);
}

std::vector<InputChunk> PartitionedBufferedState::route(
    const InputChunk& input,
    const HashRouting& routing) {
  if (input.empty()) {
    return std::vector<InputChunk>(routing.numTargets());
  }
  auto chunks = router_(input, routing);
  VELOX_CHECK_EQ(chunks.size(), routing.numTargets());
  for (const auto& chunk : chunks) {
    if (chunk.table) {
      routedTables_.push_back(chunk.table);
      break;
    }
  }
  return chunks;
}

size_t configuredPartitionRowLimit() {
  const auto maxRows =
      CudfConfig::getInstance().groupbyMaxPartitionRows.value_or(
          std::numeric_limits<cudf::size_type>::max());
  VELOX_CHECK_GT(maxRows, 0);
  return maxRows;
}

PartitionedBufferedState::Options configuredPartitionOptions(
    std::string_view planNodeId,
    size_t maxRowsPerLeaf) {
  PartitionedBufferedState::Options options;
  options.hashSeed = PartitionedBufferedState::hashSeedFor(planNodeId);
  options.maxRowsPerLeaf = maxRowsPerLeaf;
  options.maxBytesPerLeaf =
      CudfConfig::getInstance().groupbyMaxPartitionBytes.value_or(
          PartitionedBufferedState::kNoByteLimit);
  return options;
}

void recordStatePartitionsStat(
    const PartitionedBufferedState& state,
    exec::OperatorStats& stats) {
  stats.addRuntimeStat(
      kGroupbyStatePartitionsStat,
      RuntimeCounter(static_cast<int64_t>(state.numLeaves())));
}

FlushableBufferedState::FlushableBufferedState(
    BufferedStateFactory* factory,
    size_t flushRowLimit,
    uint64_t flushByteLimit)
    : factory_(factory),
      flushRowLimit_(flushRowLimit),
      flushByteLimit_(flushByteLimit) {
  VELOX_CHECK_NOT_NULL(factory_);
  VELOX_CHECK_GT(flushRowLimit_, 0);
}

void FlushableBufferedState::addInput(InputChunk input, int64_t numInputRows) {
  if (input.empty()) {
    numInputRowsSinceFlush_ += numInputRows;
    return;
  }

  if (activeState_ && activeState_->numRows() + input.size() > flushRowLimit_) {
    // The state leaves without the rows of this input.
    finalizeActiveState();
  }
  numInputRowsSinceFlush_ += numInputRows;

  if (activeState_) {
    activeState_->add(std::move(input));
  } else {
    activeState_ = factory_->create(std::move(input));
    if (!activeState_) {
      return;
    }
  }
  if (activeState_->numRows() > flushRowLimit_) {
    finalizeActiveState();
  }
}

FlushableBufferedState::Output FlushableBufferedState::getOutput(
    bool noMoreInput) {
  if (auto output = popPendingOutput(); output.vector) {
    return output;
  }

  if (activeState_ &&
      (noMoreInput || activeState_->flatSize() > flushByteLimit_)) {
    finalizeActiveState();
    return popPendingOutput();
  }

  return {};
}

bool FlushableBufferedState::empty() const {
  return !activeState_ && pendingOutputs_.empty();
}

FlushableBufferedState::Output FlushableBufferedState::popPendingOutput() {
  if (pendingOutputs_.empty()) {
    return {};
  }

  auto output = std::move(pendingOutputs_.front());
  pendingOutputs_.pop_front();
  return output;
}

void FlushableBufferedState::finalizeActiveState() {
  auto state = std::move(activeState_);
  if (auto output = state->finalize()) {
    pendingOutputs_.push_back({std::move(output), numInputRowsSinceFlush_});
    numInputRowsSinceFlush_ = 0;
  }
}

void recordPartialFlushStats(
    const FlushableBufferedState::Output& output,
    exec::OperatorStats& stats) {
  const int64_t numOutputRows = output.vector->size();
  const double aggregationPct = output.numInputRows == 0
      ? 0
      : (numOutputRows * 1.0) / output.numInputRows * 100;
  stats.addRuntimeStat(
      exec::HashAggregationStatNames::kFlushRowCount,
      RuntimeCounter(numOutputRows));
  stats.addRuntimeStat(
      exec::HashAggregationStatNames::kFlushTimes, RuntimeCounter(1));
  stats.addRuntimeStat(
      exec::HashAggregationStatNames::kPartialAggregationPct,
      RuntimeCounter(static_cast<int64_t>(aggregationPct)));
}

} // namespace facebook::velox::cudf_velox
