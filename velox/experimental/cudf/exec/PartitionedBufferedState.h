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

#include "velox/experimental/cudf/vector/CudfVector.h"

#include <cudf/hashing.hpp>
#include <cudf/partitioning.hpp>

#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::exec {
struct OperatorStats;
}

namespace facebook::velox::cudf_velox {

/// Number of hash partitions that the buffered state of a final or single
/// grouped aggregation or distinct had when its input ended.
inline constexpr std::string_view kGroupbyStatePartitionsStat{
    "groupbyStatePartitions"};

/// Describes how rows are routed to targets. A hash of the keys puts every row
/// in one of 'numBuckets' buckets, the way cudf::hash_partition() assigns rows
/// to that many partitions, and target i takes the buckets
/// [bucketBounds[i], bucketBounds[i + 1]).
///
/// Every routing of one PartitionedBufferedState uses the same keys, seed and
/// bucket count, so a row is in the same bucket whenever it is routed. Only the
/// bucket bounds differ from one routing to the next.
struct HashRouting {
  /// Indices of the key columns that are hashed.
  std::vector<cudf::size_type> keyIndices;
  /// Seed of the hash.
  uint32_t seed{cudf::DEFAULT_HASH_SEED};
  /// Number of buckets that the hash values are divided among.
  int32_t numBuckets{1};
  /// Ascending bucket numbers, one more than there are targets. The routed
  /// rows must all be in the buckets [bucketBounds.front(),
  /// bucketBounds.back()).
  std::vector<int32_t> bucketBounds;

  /// Returns the number of routing targets.
  int32_t numTargets() const {
    return static_cast<int32_t>(bucketBounds.size()) - 1;
  }
};

/// Reorders 'input' so that rows with the same routing target are contiguous.
/// Returns the reordered table and routing.numTargets() + 1 offsets: target i
/// holds rows [offsets[i], offsets[i + 1]). Costs one cudf::hash_partition()
/// of the table, whatever the number of targets.
[[nodiscard]] std::
    pair<std::unique_ptr<cudf::table>, std::vector<cudf::size_type>>
    partitionByHashRouting(
        cudf::table_view input,
        const HashRouting& routing,
        cuda::stream_ref stream,
        rmm::device_async_resource_ref mr);

/// Rows on their way into a buffered state: a view of the rows, and what keeps
/// the viewed buffers alive. A chunk with rows is one of three kinds, and has
/// the member of its kind set:
/// - an owned chunk, whose view is all of 'vector',
/// - a borrowed chunk, whose view reads columns of 'borrowedFrom',
/// - a slice of 'table', which other chunks may be slices of as well.
struct InputChunk {
  /// The rows of the chunk.
  cudf::table_view view;
  /// Stream that work on the rows is ordered on. Work on another stream that
  /// reads the rows must wait for this one.
  cuda::stream_ref stream{cudaStream_t{cudaStreamDefault}};
  /// Approximate size of the rows in bytes.
  uint64_t flatSize{0};
  /// The vector that holds exactly the rows of an owned chunk.
  CudfVectorPtr vector;
  /// The vector that the view of a borrowed chunk reads from.
  CudfVectorPtr borrowedFrom;
  /// The table that the chunk is a slice of. The table lives until its last
  /// slice is gone, so a state that keeps the rows of a slice copies them.
  std::shared_ptr<const cudf::table> table;

  /// Returns the number of rows.
  size_t size() const {
    return static_cast<size_t>(view.num_rows());
  }

  /// True if the chunk has no rows.
  bool empty() const {
    return size() == 0;
  }
};

/// Returns a chunk of all rows of 'vector', which the chunk owns.
[[nodiscard]] InputChunk makeOwnedChunk(CudfVectorPtr vector);

/// Returns a chunk of 'view', whose columns are read from 'owner' on 'stream'.
/// The chunk keeps 'owner' alive and has its flat size.
[[nodiscard]] InputChunk makeBorrowedChunk(
    CudfVectorPtr owner,
    cudf::table_view view,
    cuda::stream_ref stream);

/// Returns a chunk of all rows of 'table', which were produced on 'stream'.
[[nodiscard]] InputChunk makeTableChunk(
    std::unique_ptr<cudf::table> table,
    cuda::stream_ref stream);

/// Returns the rows of 'chunk' as a vector of their own: the vector of an
/// owned chunk, or a copy of the rows of any other chunk, made in 'pool' with
/// 'type'. Returns null for a chunk without rows. The copy is made on the
/// stream of the chunk, and the vector that a borrowed chunk reads is let go
/// when this returns, so the stream of a borrowed chunk must be the stream of
/// that vector.
[[nodiscard]] CudfVectorPtr
releaseChunk(InputChunk chunk, memory::MemoryPool* pool, const TypePtr& type);

/// Splits 'input' into one chunk per routing target. The chunks are slices of
/// one table allocated from 'mr', and each chunk's flat size is its share of
/// that table by rows. A target that gets no rows gets an empty chunk.
[[nodiscard]] std::vector<InputChunk> routeChunkByHash(
    const InputChunk& input,
    const HashRouting& routing,
    rmm::device_async_resource_ref mr);

/// Holds the buffered rows of one hash partition, or of the single partition
/// of a FlushableBufferedState. Every operator that buffers state defines its
/// own. A state that merges its rows holds one row per key, and one that only
/// buffers them may hold a key more than once.
class BufferedState {
 public:
  virtual ~BufferedState() = default;

  /// Adds the rows of 'input', which is not empty. A state that keeps the
  /// rows of a slice of a table copies them.
  virtual void add(InputChunk input) = 0;

  /// Returns the number of rows that count against the row limit. Adding a
  /// chunk raises it by the rows of the chunk at most.
  virtual size_t numRows() const = 0;

  /// Returns the approximate size of the state in bytes.
  virtual uint64_t flatSize() const = 0;

  /// Returns a cheap upper bound on flatSize() after 'input' is added.
  virtual uint64_t flatSizeWith(const InputChunk& input) const {
    return flatSize() + input.flatSize;
  }

  /// Merges the rows that the state only buffers and returns true if that
  /// changed the state. A state that would pass a limit is asked to do this
  /// before it is split.
  virtual bool compact() {
    return false;
  }

  /// Returns the rows of the state as one chunk, which is then divided among
  /// the states that replace this one. Returns an empty chunk if the state
  /// has no rows. The state is not used afterwards.
  virtual InputChunk takeRows() = 0;

  /// Returns the output of the state, or null if it has none. The state is
  /// not used afterwards.
  virtual CudfVectorPtr finalize() = 0;
};

/// Creates the buffered states of one operator.
class BufferedStateFactory {
 public:
  virtual ~BufferedStateFactory() = default;

  /// The most rows and bytes that a state can have.
  struct SizeBound {
    /// Bounds BufferedState::numRows().
    size_t rows{0};
    /// Bounds BufferedState::flatSize().
    uint64_t bytes{0};
  };

  /// Returns a cheap upper bound on the size of the state that create() makes
  /// of 'input', for a state that takes memory for every input row before it
  /// knows how many of them share a key. An input whose bound is over a limit
  /// is divided before a state is created for it. A factory that returns
  /// nothing gets its first chunk in one state, which is checked against the
  /// limits afterwards. That suits a state that merges its first chunk, or
  /// only buffers it.
  virtual std::optional<SizeBound> newStateSizeUpperBound(
      const InputChunk& /*input*/) const {
    return std::nullopt;
  }

  /// Creates a state from the first chunk of input for it, which is not
  /// empty. Returns null if the chunk leaves nothing to buffer.
  virtual std::unique_ptr<BufferedState> create(InputChunk input) = 0;

  /// Creates a state from a part of the rows that BufferedState::takeRows()
  /// returned, which is not empty. The part is a slice of a table.
  virtual std::unique_ptr<BufferedState> restore(InputChunk rows) = 0;
};

/// Keeps the buffered state of an operator that must hold all of its input
/// before it produces output, in hash partitions that each stay within a row
/// limit and a byte limit. All rows of one grouping key are in the same
/// partition. The partitions are called leaves here.
///
/// A hash of the grouping keys puts every row in one of a fixed number of
/// buckets. A leaf holds a contiguous range of buckets, and the leaves together
/// cover all of them. The state starts with one leaf that holds every bucket
/// and needs no routing. A leaf that would pass a limit is replaced by leaves
/// for parts of its bucket range; no other leaf is touched. Since a row's
/// bucket never changes, an incoming batch is hash partitioned once, straight
/// to its leaves, however often they have been split.
///
/// The bucket count bounds the number of leaves, and a leaf that holds a single
/// bucket cannot be split. Such a leaf keeps growing past both limits, up to
/// the hard row limit. The byte limit is a target only: sizes are estimates,
/// and passing it never fails.
///
/// The first input of an empty leaf whose BufferedStateFactory bounds it over a
/// limit is divided among parts of the leaf's bucket range, and no state is
/// created for the whole of it. If all of the input stays in one part, its rows
/// mostly share their keys, and the leaf takes them whole and keeps its bucket
/// range.
///
/// A leaf that would pass a limit is asked to merge what it only buffers
/// before it is split. It is kept if the input then fits in half of each
/// limit, so that the cost of merging is spread over at least that much input,
/// and split otherwise.
///
/// Routing gives the leaves slices of one table. A state copies the rows that
/// it keeps of a slice, so the table of a batch is released before addInput()
/// returns.
class PartitionedBufferedState {
 public:
  /// Seed of the routing hash. Differs from the seeds of the exchanges that may
  /// have partitioned the input by the same keys, so that their partitioning
  /// says nothing about the buckets used here.
  static constexpr uint32_t kDefaultHashSeed =
      cudf::DEFAULT_HASH_SEED ^ 0xc2b2ae35U;

  /// Returns the routing hash seed for the operator of the plan node
  /// 'planNodeId'. The seed is a hash of the id, so operators of different
  /// plan nodes rarely share one, and a batch that an upstream operator emitted
  /// from one of its leaves spreads over the buckets of the operator that
  /// receives it. All drivers of a plan node get the same seed.
  static uint32_t hashSeedFor(std::string_view planNodeId);

  /// cudf::hash_partition() has a fast path for up to this many partitions.
  static constexpr int32_t kDefaultNumBuckets = 1024;

  /// Value of Options::maxBytesPerLeaf that turns the byte limit off.
  static constexpr uint64_t kNoByteLimit = std::numeric_limits<uint64_t>::max();

  /// Limits of the leaves and parameters of the routing hash.
  struct Options {
    /// A leaf that would hold more rows than this is split.
    size_t maxRowsPerLeaf{0};
    /// The most rows that a leaf can hold. Only a leaf that cannot be split
    /// grows beyond maxRowsPerLeaf.
    size_t hardMaxRowsPerLeaf{std::numeric_limits<cudf::size_type>::max()};
    /// A leaf whose flat size would exceed this many bytes is split.
    uint64_t maxBytesPerLeaf{kNoByteLimit};
    /// Number of hash buckets, which is the most leaves that the state can
    /// split into. At least 2.
    int32_t numBuckets{kDefaultNumBuckets};
    /// Seed of the routing hash, see hashSeedFor().
    uint32_t hashSeed{kDefaultHashSeed};
  };

  /// Splits a chunk into one chunk per target of a routing, the way
  /// routeChunkByHash() does.
  using Router = std::function<
      std::vector<InputChunk>(const InputChunk&, const HashRouting&)>;

  /// Returns the router of the operators: routeChunkByHash() into temporary
  /// memory, since a routed table does not outlive addInput().
  static Router hashRouter();

  /// Starts with one leaf that holds every bucket. 'factory' creates the
  /// states of the leaves and must outlive this object. 'keyIndices' are the
  /// grouping key columns of the chunks passed to addInput(), and 'router'
  /// routes those chunks by them.
  PartitionedBufferedState(
      BufferedStateFactory* factory,
      std::vector<cudf::size_type> keyIndices,
      Router router,
      const Options& options);

  /// Routes the rows of 'input' to their leaves. A leaf that the rows take
  /// past a limit is split as the class comment describes. Ignores an input
  /// without rows. Throws a user error if a leaf that holds a single bucket
  /// would pass Options::hardMaxRowsPerLeaf.
  void addInput(InputChunk input);

  /// Finalizes leaves in bucket order until one gives an output, and returns
  /// that output. Returns null when no leaf is left.
  CudfVectorPtr drainNextOutput();

  /// True if no leaf holds state.
  bool empty() const;

  /// Number of leaves, including the ones that hold no rows.
  size_t numLeaves() const {
    return leaves_.size();
  }

 private:
  // Adds 'input' to the leaf. With 'divideFirst', the first input of an empty
  // leaf is divided among parts of its bucket range when the state it makes
  // could be past a limit.
  void insert(size_t leafIndex, InputChunk input, bool divideFirst);

  // Replaces the leaf by leaves for parts of its bucket range and gives each
  // its share of the leaf's rows and of 'input'. The leaf may be empty if the
  // factory bounds the size of a new state, and 'input' may be empty
  // otherwise.
  void splitLeaf(size_t leafIndex, InputChunk input);

  // Has a leaf that is past a limit merge the rows that it only buffers, and
  // splits it if it is still past a limit.
  void ensureLeafWithinLimits(size_t leafIndex);

  // True if the factory bounds the size of a new state, a state created from
  // 'input' could be past the row limit or the byte limit, and the empty leaf
  // has more than one bucket to divide the input among.
  bool newStateCouldPassLimits(size_t leafIndex, const InputChunk& input) const;

  // Routes 'input' with 'router_' and remembers the table that the returned
  // chunks are slices of.
  std::vector<InputChunk> route(
      const InputChunk& input,
      const HashRouting& routing);

  BufferedStateFactory* const factory_;
  const Router router_;
  const Options options_;
  // The states of the leaves in bucket order. Null for a leaf without rows.
  // Leaf i holds the buckets
  // [routing_.bucketBounds[i], routing_.bucketBounds[i + 1]).
  std::vector<std::unique_ptr<BufferedState>> leaves_;
  // Routes an incoming batch to 'leaves_'.
  HashRouting routing_;
  // The tables that the current addInput() call has routed chunks into. They
  // must all be released when the call returns.
  std::vector<std::weak_ptr<const cudf::table>> routedTables_;
  // Index of the first leaf that drainNextOutput() has yet to finalize.
  size_t nextLeafToDrain_{0};
};

/// Returns the row limit that CudfConfig sets for the buffered state of an
/// aggregation: CudfConfig::groupbyMaxPartitionRows, or the most rows that one
/// cuDF table holds when it is not set. It is the row limit of a leaf of a
/// group-by on the regular path and of a distinct, and the flush row limit of
/// their partial steps.
size_t configuredPartitionRowLimit();

/// Returns the options that CudfConfig sets for the state of the operator of
/// the plan node 'planNodeId': the seed of that plan node, the byte target
/// CudfConfig::groupbyMaxPartitionBytes, and 'maxRowsPerLeaf' as the row
/// limit.
PartitionedBufferedState::Options configuredPartitionOptions(
    std::string_view planNodeId,
    size_t maxRowsPerLeaf);

/// Adds the number of leaves of 'state' to 'stats' as
/// kGroupbyStatePartitionsStat. The number is final once the operator has all
/// of its input, so an operator calls this once from noMoreInput().
void recordStatePartitionsStat(
    const PartitionedBufferedState& state,
    exec::OperatorStats& stats);

/// Keeps the buffered state of a partial or intermediate aggregation step in
/// one BufferedState, and sends it downstream when it is full instead of
/// splitting it.
class FlushableBufferedState {
 public:
  /// The state is flushed when it would hold more than 'flushRowLimit' rows,
  /// or when its flat size is over 'flushByteLimit' bytes. 'factory' creates
  /// the state and must outlive this object.
  FlushableBufferedState(
      BufferedStateFactory* factory,
      size_t flushRowLimit,
      uint64_t flushByteLimit);

  /// A flushed state.
  struct Output {
    /// The rows of the state. Null if there is nothing to flush.
    CudfVectorPtr vector;
    /// The number of input rows that the state was built from. A state that
    /// is flushed to make room for an input does not include the rows of that
    /// input.
    int64_t numInputRows{0};
  };

  /// Adds 'input' to the active state. 'numInputRows' is the number of rows of
  /// the operator's input batch that 'input' was made of, and 'input' is empty
  /// if the batch leaves nothing to buffer. A state that could pass the row
  /// limit with the input is flushed first, and the input starts a new state.
  /// A state that is past the row limit with the input is flushed as well.
  /// Flushed states wait for getOutput().
  void addInput(InputChunk input, int64_t numInputRows);

  /// Returns the oldest flushed state. If none waits, flushes the active
  /// state if it is over the byte limit or 'noMoreInput' is true, and returns
  /// it. Returns an Output without a vector if there is nothing to flush, or
  /// if the flushed state gives no output.
  Output getOutput(bool noMoreInput);

  /// True if there is no active state and no flushed state waits for
  /// getOutput().
  bool empty() const;

 private:
  // Returns the oldest flushed state, or an Output without a vector if none
  // waits.
  Output popPendingOutput();

  // Finalizes the active state and queues its output, if it gives one.
  void finalizeActiveState();

  BufferedStateFactory* const factory_;
  const size_t flushRowLimit_;
  const uint64_t flushByteLimit_;
  // The number of input rows received since the last state that gave an
  // output was finalized.
  int64_t numInputRowsSinceFlush_{0};
  // The active state. Null until the first input after a flush.
  std::unique_ptr<BufferedState> activeState_;
  // The flushed states that getOutput() has yet to return.
  std::deque<Output> pendingOutputs_;
};

/// Adds the runtime stats of one flush of a partial aggregation to 'stats':
/// the flushed rows, the flush itself, and the flushed rows as a percentage of
/// the input rows they were built from.
void recordPartialFlushStats(
    const FlushableBufferedState::Output& output,
    exec::OperatorStats& stats);

} // namespace facebook::velox::cudf_velox
