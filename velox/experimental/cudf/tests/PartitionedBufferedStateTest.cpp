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
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <cudf/copying.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <folly/ScopeGuard.h>
#include <gmock/gmock.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <limits>
#include <numeric>
#include <thread>
#include <unordered_map>

using namespace facebook::velox;
using namespace facebook::velox::test;

namespace facebook::velox::cudf_velox {
namespace {

// Creates states that keep their rows in one table, like the states of the
// operators, and routes the way a test asks for.
class TableStateFactory final : public BufferedStateFactory {
 public:
  // The size that a state reports for each of its rows. A fixed number, so
  // that the byte limit tests do not depend on how cuDF allocates a column.
  static constexpr uint64_t kRowBytes = 8;

  TableStateFactory(memory::MemoryPool* pool, RowTypePtr rowType)
      : pool_(pool), rowType_(std::move(rowType)) {}

  // Bounds a new state by its input if setBoundsNewStates() was called, like
  // a factory whose states allocate room for every row of their first chunk.
  std::optional<SizeBound> newStateSizeUpperBound(
      const InputChunk& input) const override {
    if (!boundsNewStates_) {
      return std::nullopt;
    }
    return SizeBound{input.size(), input.size() * kRowBytes};
  }

  std::unique_ptr<BufferedState> create(InputChunk input) override {
    maxCreatedStateRows_ = std::max(maxCreatedStateRows_, input.size());
    return std::make_unique<State>(*this, own(std::move(input)), true);
  }

  std::unique_ptr<BufferedState> restore(InputChunk rows) override {
    // A state is asked to compact before it is split, so its rows are not
    // compacted again.
    return std::make_unique<State>(*this, own(std::move(rows)), false);
  }

  // Returns a router that routes on the host with the hash set by
  // setPartitioning(), or on the device with the hash of the keys when none
  // is set, and counts what it routes. This factory must outlive the router.
  PartitionedBufferedState::Router router() {
    return [this](const InputChunk& input, const HashRouting& routing) {
      return route(input, routing);
    };
  }

  void setPartitioning(
      std::function<std::vector<int64_t>(const InputChunk&)> extractKeys,
      std::function<InputChunk(const std::vector<int64_t>&)> makeChunk,
      std::function<uint32_t(int64_t)> hashFn) {
    extractKeys_ = std::move(extractKeys);
    makeChunk_ = std::move(makeChunk);
    hashFn_ = std::move(hashFn);
  }

  // Has the states remove their duplicate keys when asked to compact, like a
  // state that takes input without merging it. Needs setPartitioning().
  void setCompactsStates() {
    compactsStates_ = true;
  }

  void setBoundsNewStates() {
    boundsNewStates_ = true;
  }

  // Has the states keep the slices of routed tables that they are given,
  // which a state must not do.
  void setKeepsSlices() {
    keepsSlices_ = true;
  }

  // The most rows that create() was given at once.
  size_t maxCreatedStateRows() const {
    return maxCreatedStateRows_;
  }

  size_t numCompactions() const {
    return numCompactions_;
  }

  size_t numRouteCalls() const {
    return numRouteCalls_;
  }

  size_t numRoutedRows() const {
    return numRoutedRows_;
  }

  void resetRouteCounters() {
    numRouteCalls_ = 0;
    numRoutedRows_ = 0;
  }

  // The number of tables that routing on the device has made, and how many
  // of them are still allocated.
  size_t numRoutedTables() const {
    return routedTables_.size();
  }

  size_t numLiveRoutedTables() const {
    return std::count_if(
        routedTables_.begin(), routedTables_.end(), [](const auto& table) {
          return !table.expired();
        });
  }

 private:
  class State final : public BufferedState {
   public:
    State(TableStateFactory& factory, InputChunk chunk, bool dirty)
        : factory_(factory), chunk_(std::move(chunk)), dirty_(dirty) {}

    void add(InputChunk input) override {
      chunk_ = factory_.mergeChunks(std::move(chunk_), std::move(input));
      dirty_ = true;
    }

    size_t numRows() const override {
      return chunk_.size();
    }

    uint64_t flatSize() const override {
      return chunk_.size() * kRowBytes;
    }

    uint64_t flatSizeWith(const InputChunk& input) const override {
      return (chunk_.size() + input.size()) * kRowBytes;
    }

    bool compact() override {
      if (!factory_.compactsStates_ || !dirty_) {
        return false;
      }
      auto keys = factory_.extractKeys_(chunk_);
      std::sort(keys.begin(), keys.end());
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
      chunk_ = factory_.makeChunk_(keys);
      dirty_ = false;
      ++factory_.numCompactions_;
      return true;
    }

    InputChunk takeRows() override {
      return std::move(chunk_);
    }

    CudfVectorPtr finalize() override {
      return releaseChunk(std::move(chunk_), factory_.pool_, factory_.rowType_);
    }

   private:
    TableStateFactory& factory_;
    InputChunk chunk_;
    // True if rows were added since compact() last ran.
    bool dirty_;
  };

  // Returns 'chunk' with rows of its own, as a state must keep them.
  InputChunk own(InputChunk chunk) const {
    if (keepsSlices_) {
      return chunk;
    }
    return makeOwnedChunk(releaseChunk(std::move(chunk), pool_, rowType_));
  }

  InputChunk mergeChunks(InputChunk left, InputChunk right) const {
    if (left.empty()) {
      return own(std::move(right));
    }
    if (right.empty()) {
      return left;
    }

    auto stream = left.stream;
    std::vector<cudf::table_view> views{left.view, right.view};
    std::vector<cuda::stream_ref> inputStreams{left.stream, right.stream};
    auto mergedTable =
        concatenateViews(views, inputStreams, stream, get_output_mr());
    auto merged = std::make_shared<CudfVector>(
        pool_,
        rowType_,
        mergedTable->num_rows(),
        std::move(mergedTable),
        stream);
    return makeOwnedChunk(std::move(merged));
  }

  std::vector<InputChunk> route(
      const InputChunk& input,
      const HashRouting& routing) {
    ++numRouteCalls_;
    numRoutedRows_ += input.size();
    if (!hashFn_) {
      auto chunks = routeChunkByHash(input, routing, get_temp_mr());
      for (const auto& chunk : chunks) {
        if (chunk.table) {
          routedTables_.push_back(chunk.table);
          break;
        }
      }
      return chunks;
    }

    std::vector<std::vector<int64_t>> buckets(routing.numTargets());
    for (auto key : extractKeys_(input)) {
      const auto bucket =
          static_cast<int32_t>(hashFn_(key) % routing.numBuckets);
      VELOX_CHECK_GE(bucket, routing.bucketBounds.front());
      VELOX_CHECK_LT(bucket, routing.bucketBounds.back());
      const auto target = std::upper_bound(
                              routing.bucketBounds.begin(),
                              routing.bucketBounds.end(),
                              bucket) -
          routing.bucketBounds.begin() - 1;
      buckets[target].push_back(key);
    }

    std::vector<InputChunk> partitions(routing.numTargets());
    for (int32_t i = 0; i < routing.numTargets(); ++i) {
      if (!buckets[i].empty()) {
        partitions[i] = makeChunk_(buckets[i]);
      }
    }
    return partitions;
  }

  memory::MemoryPool* pool_;
  RowTypePtr rowType_;

  std::function<std::vector<int64_t>(const InputChunk&)> extractKeys_;
  std::function<InputChunk(const std::vector<int64_t>&)> makeChunk_;
  std::function<uint32_t(int64_t)> hashFn_;
  size_t numRouteCalls_{0};
  size_t numRoutedRows_{0};
  std::vector<std::weak_ptr<const cudf::table>> routedTables_;
  bool compactsStates_{false};
  size_t numCompactions_{0};
  bool boundsNewStates_{false};
  size_t maxCreatedStateRows_{0};
  bool keepsSlices_{false};
};

class PartitionedBufferedStateTest : public ::testing::Test,
                                     public VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    registerCudf();
  }

  void TearDown() override {
    unregisterCudf();
  }

  CudfVectorPtr makeCudfVector(const std::vector<int64_t>& keys) {
    auto row = makeRowVector({"c0"}, {makeFlatVector<int64_t>(keys)});
    auto stream = cudfGlobalStreamPool().get_stream();
    auto table =
        with_arrow::toCudfTable(row, pool_.get(), stream, get_output_mr());
    stream.sync();
    return std::make_shared<CudfVector>(
        pool_.get(), rowType_, row->size(), std::move(table), stream);
  }

  // Makes a factory that routes on the host by 'hashFn' of the key.
  std::unique_ptr<TableStateFactory> makeHostFactory(
      std::function<uint32_t(int64_t)> hashFn) {
    auto factory = std::make_unique<TableStateFactory>(pool_.get(), rowType_);
    factory->setPartitioning(
        [this](const InputChunk& input) { return toKeys(input); },
        [this](const std::vector<int64_t>& keys) { return makeChunk(keys); },
        std::move(hashFn));
    return factory;
  }

  // Makes a state of the states of 'factory' that routes with its router.
  static PartitionedBufferedState makeState(
      TableStateFactory& factory,
      const PartitionedBufferedState::Options& options) {
    return PartitionedBufferedState(
        &factory, std::vector<cudf::size_type>{0}, factory.router(), options);
  }

  InputChunk makeChunk(const std::vector<int64_t>& keys) {
    return makeOwnedChunk(makeCudfVector(keys));
  }

  std::vector<int64_t> toKeys(cudf::table_view view, cuda::stream_ref stream) {
    auto row = with_arrow::toVeloxColumn(
        view, pool_.get(), rowType_, "", stream, get_output_mr());
    stream.sync();

    std::vector<int64_t> keys;
    auto* flatKeys = row->childAt(0)->as<FlatVector<int64_t>>();
    keys.reserve(row->size());
    for (vector_size_t i = 0; i < row->size(); ++i) {
      keys.push_back(flatKeys->valueAt(i));
    }
    return keys;
  }

  std::vector<int64_t> toKeys(const InputChunk& input) {
    return toKeys(input.view, input.stream);
  }

  std::vector<int64_t> toKeys(const CudfVectorPtr& output) {
    return toKeys(output->getTableView(), output->stream());
  }

  // Returns the keys 0 to 'numKeys' - 1 by the target that 'routing' gives
  // them on the device.
  std::vector<std::vector<int64_t>> keysByTarget(
      int64_t numKeys,
      const HashRouting& routing) {
    std::vector<int64_t> keys(numKeys);
    std::iota(keys.begin(), keys.end(), 0);
    auto input = makeChunk(keys);
    auto [table, offsets] = partitionByHashRouting(
        input.view, routing, input.stream, get_output_mr());
    const auto routedKeys = toKeys(table->view(), input.stream);
    std::vector<std::vector<int64_t>> targets(routing.numTargets());
    for (int32_t target = 0; target < routing.numTargets(); ++target) {
      targets[target].assign(
          routedKeys.begin() + offsets[target],
          routedKeys.begin() + offsets[target + 1]);
    }
    return targets;
  }

  std::vector<std::vector<int64_t>> drainAll(PartitionedBufferedState& state) {
    std::vector<std::vector<int64_t>> outputs;
    while (auto output = state.drainNextOutput()) {
      auto keys = toKeys(output);
      std::sort(keys.begin(), keys.end());
      outputs.push_back(std::move(keys));
    }

    std::sort(outputs.begin(), outputs.end());
    return outputs;
  }

  RowTypePtr rowType_{ROW({"c0"}, {BIGINT()})};
};

// The tests that route on the host use eight buckets and a key's value as its
// hash, so key k is in bucket k % 8.
TEST_F(PartitionedBufferedStateTest, mergesLeafDirectlyBelowCap) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  auto state = makeState(*factory, {.maxRowsPerLeaf = 10, .numBuckets = 8});

  state.addInput(makeChunk({1, 2}));
  state.addInput(makeChunk({3, 4}));

  // Nothing is routed while one leaf holds everything.
  EXPECT_EQ(factory->numRouteCalls(), 0);
  EXPECT_EQ(state.numLeaves(), 1);
  EXPECT_EQ(drainAll(state), (std::vector<std::vector<int64_t>>{{1, 2, 3, 4}}));
  EXPECT_TRUE(state.empty());
}

TEST_F(PartitionedBufferedStateTest, topLevelSplitKeepsRoutingStable) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  auto state = makeState(*factory, {.maxRowsPerLeaf = 3, .numBuckets = 8});

  state.addInput(makeChunk({0, 1}));
  // Splits into the buckets [0, 4) and [4, 8).
  state.addInput(makeChunk({4, 5}));
  EXPECT_EQ(state.numLeaves(), 2);

  state.addInput(makeChunk({2, 6}));

  EXPECT_EQ(state.numLeaves(), 2);
  EXPECT_EQ(
      drainAll(state),
      (std::vector<std::vector<int64_t>>{{0, 1, 2}, {4, 5, 6}}));
  EXPECT_TRUE(state.empty());
}

TEST_F(PartitionedBufferedStateTest, overflowingChildSplitsAgain) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  auto state = makeState(*factory, {.maxRowsPerLeaf = 2, .numBuckets = 8});

  state.addInput(makeChunk({0, 2}));
  // Splits into [0, 4) and [4, 8). The first child then holds {0, 2} and gets
  // 1, so it splits again into [0, 2) and [2, 4). The second child stays as
  // it is.
  state.addInput(makeChunk({1, 4}));
  EXPECT_EQ(state.numLeaves(), 3);

  // Reaches the leaf [2, 4) without passing through its parent.
  state.addInput(makeChunk({3}));

  EXPECT_EQ(state.numLeaves(), 3);
  EXPECT_EQ(
      drainAll(state),
      (std::vector<std::vector<int64_t>>{{0, 1}, {2, 3}, {4}}));
  EXPECT_TRUE(state.empty());
}

TEST_F(PartitionedBufferedStateTest, splitThatSeparatesNothingGoesOn) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  auto state = makeState(*factory, {.maxRowsPerLeaf = 2, .numBuckets = 8});

  // All three rows are in the first half of the buckets, so the first split
  // leaves them together and the half is split again.
  state.addInput(makeChunk({0, 1, 3}));
  EXPECT_EQ(state.numLeaves(), 3);

  // The second half of the buckets is an empty leaf until a row arrives.
  state.addInput(makeChunk({5}));

  EXPECT_EQ(state.numLeaves(), 3);
  EXPECT_EQ(
      drainAll(state), (std::vector<std::vector<int64_t>>{{0, 1}, {3}, {5}}));
  EXPECT_TRUE(state.empty());
}

TEST_F(PartitionedBufferedStateTest, singleBucketGrowsUpToHardLimit) {
  // Every key is in bucket 0.
  auto factory = makeHostFactory([](int64_t /*key*/) { return 0U; });
  auto state = makeState(
      *factory,
      {.maxRowsPerLeaf = 2, .hardMaxRowsPerLeaf = 4, .numBuckets = 8});

  state.addInput(makeChunk({1}));
  state.addInput(makeChunk({2}));
  EXPECT_EQ(state.numLeaves(), 1);

  // The third row does not fit. The leaf is split down to bucket 0 alone,
  // which cannot be split and takes the row.
  state.addInput(makeChunk({3}));
  EXPECT_EQ(state.numLeaves(), 4);
  state.addInput(makeChunk({4}));

  VELOX_ASSERT_USER_THROW(
      state.addInput(makeChunk({5})),
      "(5 vs. 4) Cannot partition buffered state any further: the distinct "
      "keys of one hash bucket and the rows being added exceed the row limit "
      "of a partition. Number of hash buckets: 8");
  EXPECT_EQ(state.numLeaves(), 4);
  EXPECT_EQ(drainAll(state), (std::vector<std::vector<int64_t>>{{1, 2, 3, 4}}));
}

// A leaf that only buffers its input is asked to merge it before it is split.
TEST_F(PartitionedBufferedStateTest, mergingBufferedRowsAvoidsSplit) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  factory->setCompactsStates();
  auto state = makeState(*factory, {.maxRowsPerLeaf = 8, .numBuckets = 8});

  for (int32_t i = 0; i < 4; ++i) {
    state.addInput(makeChunk({1, 2}));
  }
  // The leaf is full and nothing has been merged.
  EXPECT_EQ(factory->numCompactions(), 0);

  // Two more rows do not fit. Merging leaves the keys 1 and 2, and the input
  // then fits in half of the limit.
  state.addInput(makeChunk({1, 3}));
  EXPECT_EQ(factory->numCompactions(), 1);
  EXPECT_EQ(state.numLeaves(), 1);
  EXPECT_EQ(drainAll(state), (std::vector<std::vector<int64_t>>{{1, 1, 2, 3}}));
}

TEST_F(PartitionedBufferedStateTest, splitsWhenMergingFreesTooLittle) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  factory->setCompactsStates();
  auto state = makeState(*factory, {.maxRowsPerLeaf = 8, .numBuckets = 8});

  state.addInput(makeChunk({0, 1, 2, 3}));
  state.addInput(makeChunk({4, 5, 0, 1}));
  // Merging leaves six keys. With one more row that is over half of the
  // limit, so the leaf is split into the buckets [0, 4) and [4, 8).
  state.addInput(makeChunk({6}));
  EXPECT_EQ(factory->numCompactions(), 1);
  EXPECT_EQ(state.numLeaves(), 2);
  EXPECT_EQ(
      drainAll(state),
      (std::vector<std::vector<int64_t>>{{0, 1, 2, 3}, {4, 5, 6}}));
}

TEST_F(PartitionedBufferedStateTest, mergesOversizedFirstBatch) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  factory->setCompactsStates();
  auto state = makeState(*factory, {.maxRowsPerLeaf = 3, .numBuckets = 8});

  // Four rows are over the limit, the two keys they hold are not.
  state.addInput(makeChunk({1, 1, 2, 2}));
  EXPECT_EQ(factory->numCompactions(), 1);
  EXPECT_EQ(state.numLeaves(), 1);
  EXPECT_EQ(drainAll(state), (std::vector<std::vector<int64_t>>{{1, 2}}));
}

TEST_F(PartitionedBufferedStateTest, oversizedFirstBatchIsDividedFirst) {
  const auto rowBytes = TableStateFactory::kRowBytes;
  const PartitionedBufferedState::Options settings[] = {
      {.maxRowsPerLeaf = 3, .numBuckets = 8},
      {.maxRowsPerLeaf = 100, .maxBytesPerLeaf = 3 * rowBytes, .numBuckets = 8},
  };

  for (const auto& options : settings) {
    SCOPED_TRACE(options.maxRowsPerLeaf);
    {
      auto factory = makeHostFactory(
          [](int64_t key) { return static_cast<uint32_t>(key); });
      factory->setBoundsNewStates();
      auto state = makeState(*factory, options);

      // Eight rows are over the limit of three, so the buckets are divided
      // in three parts before a leaf is created.
      state.addInput(makeChunk({0, 1, 2, 3, 4, 5, 6, 7}));
      EXPECT_EQ(factory->maxCreatedStateRows(), 3);
      EXPECT_EQ(state.numLeaves(), 3);
      EXPECT_EQ(
          drainAll(state),
          (std::vector<std::vector<int64_t>>{{0, 1}, {2, 3, 4}, {5, 6, 7}}));
    }
    {
      auto factory = makeHostFactory(
          [](int64_t key) { return static_cast<uint32_t>(key); });
      factory->setBoundsNewStates();
      auto state = makeState(*factory, options);

      // Every row is in bucket 0. The buckets are divided until that bucket
      // is alone, and its leaf takes the rows although they are over the
      // limit.
      state.addInput(makeChunk({0, 8, 16, 24}));
      EXPECT_EQ(factory->maxCreatedStateRows(), 4);
      EXPECT_EQ(state.numLeaves(), 4);
      EXPECT_EQ(
          drainAll(state), (std::vector<std::vector<int64_t>>{{0, 8, 16, 24}}));
    }
  }
}

TEST_F(PartitionedBufferedStateTest, firstBatchOfOneKeyIsDividedOnce) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  factory->setBoundsNewStates();
  factory->setCompactsStates();
  auto state = makeState(*factory, {.maxRowsPerLeaf = 3, .numBuckets = 8});

  // Four rows are over the limit, so they are divided, and stay together.
  // The leaf takes them whole, finds a single key and keeps every bucket.
  state.addInput(makeChunk({5, 5, 5, 5}));
  EXPECT_EQ(factory->numRouteCalls(), 1);
  EXPECT_EQ(factory->maxCreatedStateRows(), 4);
  EXPECT_EQ(factory->numCompactions(), 1);
  EXPECT_EQ(state.numLeaves(), 1);

  // With one leaf, later batches are not routed. The leaf is within its
  // limit, so the new row is not compacted into the one already there.
  state.addInput(makeChunk({5}));
  EXPECT_EQ(factory->numRouteCalls(), 1);
  EXPECT_EQ(drainAll(state), (std::vector<std::vector<int64_t>>{{5, 5}}));
}

TEST_F(PartitionedBufferedStateTest, byteLimitSplitsLeaf) {
  const auto rowBytes = TableStateFactory::kRowBytes;

  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  auto state = makeState(
      *factory,
      {.maxRowsPerLeaf = 100,
       .maxBytesPerLeaf = 3 * rowBytes,
       .numBuckets = 8});

  state.addInput(makeChunk({0, 1}));
  EXPECT_EQ(state.numLeaves(), 1);
  // Four rows are over the byte limit, far below the row limit.
  state.addInput(makeChunk({4, 5}));
  EXPECT_EQ(state.numLeaves(), 2);
  // Three rows are not.
  state.addInput(makeChunk({2, 6}));
  EXPECT_EQ(state.numLeaves(), 2);

  // A batch far over the limit is divided into as many leaves as it needs.
  state.addInput(makeChunk({8, 9, 10, 11, 16, 17, 18, 19}));
  EXPECT_EQ(state.numLeaves(), 5);

  EXPECT_EQ(
      drainAll(state),
      (std::vector<std::vector<int64_t>>{
          {0, 8, 16}, {1, 9, 17}, {2, 10, 18}, {4, 5, 6}, {11, 19}}));
  EXPECT_TRUE(state.empty());
}

TEST_F(PartitionedBufferedStateTest, byteLimitIsATarget) {
  const auto rowBytes = TableStateFactory::kRowBytes;

  // Every key is in bucket 0.
  auto factory = makeHostFactory([](int64_t /*key*/) { return 0U; });
  auto state = makeState(
      *factory,
      {.maxRowsPerLeaf = 100,
       .maxBytesPerLeaf = 2 * rowBytes,
       .numBuckets = 8});

  // The leaf is split down to bucket 0 alone and then keeps growing: passing
  // the byte limit does not fail.
  for (int64_t key = 1; key <= 6; ++key) {
    state.addInput(makeChunk({key}));
  }
  EXPECT_EQ(state.numLeaves(), 4);
  EXPECT_EQ(
      drainAll(state), (std::vector<std::vector<int64_t>>{{1, 2, 3, 4, 5, 6}}));
  EXPECT_TRUE(state.empty());
}

TEST_F(PartitionedBufferedStateTest, splitLeavesAreRoutedOnce) {
  auto factory =
      makeHostFactory([](int64_t key) { return static_cast<uint32_t>(key); });
  auto state = makeState(*factory, {.maxRowsPerLeaf = 2, .numBuckets = 8});

  // Eight rows need four leaves of two rows, so the first split divides the
  // buckets in four.
  state.addInput(makeChunk({0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_EQ(state.numLeaves(), 4);

  // Keys 8 and 10 are in buckets 0 and 2. Their leaves overflow and split
  // into single buckets.
  state.addInput(makeChunk({8, 10}));
  EXPECT_EQ(state.numLeaves(), 6);

  // A batch for leaves that are the result of two splits is partitioned in
  // one pass over its rows, not once per split.
  factory->resetRouteCounters();
  state.addInput(makeChunk({9, 11}));
  EXPECT_EQ(factory->numRouteCalls(), 1);
  EXPECT_EQ(factory->numRoutedRows(), 2);
  EXPECT_EQ(state.numLeaves(), 6);

  EXPECT_EQ(
      drainAll(state),
      (std::vector<std::vector<int64_t>>{
          {0, 8}, {1, 9}, {2, 10}, {3, 11}, {4, 5}, {6, 7}}));
  EXPECT_TRUE(state.empty());
}

// A row must be in the same bucket whenever it is routed: that is what lets a
// leaf split in place.
TEST_F(PartitionedBufferedStateTest, deviceRoutingIsConsistent) {
  std::vector<int64_t> keys(1'000);
  std::iota(keys.begin(), keys.end(), 0);
  auto input = makeChunk(keys);

  HashRouting routing;
  routing.keyIndices = {0};
  routing.seed = PartitionedBufferedState::kDefaultHashSeed;
  routing.numBuckets = 16;

  // Routes 'rows' and returns the target of each key, or -1 for a key that is
  // not in 'rows'.
  auto targetsOf = [&](cudf::table_view rows, const HashRouting& routing) {
    auto [table, offsets] =
        partitionByHashRouting(rows, routing, input.stream, get_output_mr());
    EXPECT_EQ(offsets.size(), routing.numTargets() + 1);
    EXPECT_EQ(table->num_rows(), rows.num_rows());
    const auto routedKeys = toKeys(table->view(), input.stream);
    std::vector<int32_t> targets(keys.size(), -1);
    for (int32_t target = 0; target < routing.numTargets(); ++target) {
      for (auto row = offsets[target]; row < offsets[target + 1]; ++row) {
        targets[routedKeys[row]] = target;
      }
    }
    return targets;
  };

  routing.bucketBounds = {0, 8, 16};
  const auto halves = targetsOf(input.view, routing);

  routing.bucketBounds = {0, 4, 8, 12, 16};
  const auto quarters = targetsOf(input.view, routing);

  routing.bucketBounds = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  const auto buckets = targetsOf(input.view, routing);

  std::vector<size_t> rowsPerBucket(16, 0);
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_GE(buckets[i], 0);
    ASSERT_EQ(buckets[i] / 4, quarters[i]) << "key " << keys[i];
    ASSERT_EQ(buckets[i] / 8, halves[i]) << "key " << keys[i];
    ++rowsPerBucket[buckets[i]];
  }
  // The hash spreads the keys over all buckets.
  for (auto rows : rowsPerBucket) {
    EXPECT_GT(rows, 20);
  }

  // Splitting the rows of one target, as a leaf split does, sends each row to
  // the part that holds its bucket.
  routing.bucketBounds = {0, 4, 8, 12, 16};
  auto [table, offsets] = partitionByHashRouting(
      input.view, routing, input.stream, get_output_mr());
  auto secondQuarter = cudf::slice(
      table->view(),
      std::vector<cudf::size_type>{offsets[1], offsets[2]},
      input.stream);
  routing.bucketBounds = {4, 6, 8};
  const auto parts = targetsOf(secondQuarter.front(), routing);
  for (size_t i = 0; i < keys.size(); ++i) {
    if (quarters[i] == 1) {
      ASSERT_EQ(parts[i], (buckets[i] - 4) / 2) << "key " << keys[i];
    } else {
      ASSERT_EQ(parts[i], -1) << "key " << keys[i];
    }
  }
}

// A batch that one operator emits from one of its leaves must not stay in one
// part of the bucket range of the operator that receives it. Each operator
// routes with its own seed for that.
TEST_F(PartitionedBufferedStateTest, operatorsRouteWithDifferentSeeds) {
  const auto upstreamSeed = PartitionedBufferedState::hashSeedFor("1");
  const auto downstreamSeed = PartitionedBufferedState::hashSeedFor("2");
  EXPECT_NE(upstreamSeed, downstreamSeed);
  EXPECT_EQ(upstreamSeed, PartitionedBufferedState::hashSeedFor("1"));

  std::vector<int64_t> keys(1'000);
  std::iota(keys.begin(), keys.end(), 0);
  auto input = makeChunk(keys);

  HashRouting halves;
  halves.keyIndices = {0};
  halves.numBuckets = 16;
  halves.bucketBounds = {0, 8, 16};

  // The lower half of the buckets of the upstream operator.
  halves.seed = upstreamSeed;
  auto [upstream, upstreamOffsets] =
      partitionByHashRouting(input.view, halves, input.stream, get_output_mr());
  const auto leaf = cudf::slice(
      upstream->view(),
      std::vector<cudf::size_type>{upstreamOffsets[0], upstreamOffsets[1]},
      input.stream)[0];
  ASSERT_GT(leaf.num_rows(), 400);

  // Returns the rows of 'leaf' in each half of the buckets under 'seed'.
  auto rowsPerHalf = [&](uint32_t seed) {
    halves.seed = seed;
    auto [table, offsets] =
        partitionByHashRouting(leaf, halves, input.stream, get_output_mr());
    return std::vector<int32_t>{
        offsets[1] - offsets[0], offsets[2] - offsets[1]};
  };

  EXPECT_THAT(
      rowsPerHalf(upstreamSeed), testing::ElementsAre(leaf.num_rows(), 0));
  EXPECT_THAT(
      rowsPerHalf(downstreamSeed),
      testing::Each(testing::Gt(leaf.num_rows() / 4)));
}

// The group-by and the distinct operators take the limits of their states from
// CudfConfig through the same two functions.
TEST_F(PartitionedBufferedStateTest, configuredLimitsComeFromCudfConfig) {
  auto& config = CudfConfig::getInstance();
  const auto savedMaxRows = config.groupbyMaxPartitionRows;
  const auto savedMaxBytes = config.groupbyMaxPartitionBytes;
  SCOPE_EXIT {
    config.groupbyMaxPartitionRows = savedMaxRows;
    config.groupbyMaxPartitionBytes = savedMaxBytes;
  };

  {
    config.groupbyMaxPartitionRows = std::nullopt;
    config.groupbyMaxPartitionBytes = std::nullopt;
    EXPECT_EQ(
        configuredPartitionRowLimit(),
        std::numeric_limits<cudf::size_type>::max());
    const auto options = configuredPartitionOptions("7", 1'000);
    EXPECT_EQ(options.maxRowsPerLeaf, 1'000);
    EXPECT_EQ(options.maxBytesPerLeaf, PartitionedBufferedState::kNoByteLimit);
    EXPECT_EQ(options.hashSeed, PartitionedBufferedState::hashSeedFor("7"));
    EXPECT_EQ(
        options.hardMaxRowsPerLeaf,
        std::numeric_limits<cudf::size_type>::max());
    EXPECT_EQ(options.numBuckets, PartitionedBufferedState::kDefaultNumBuckets);
  }

  {
    config.groupbyMaxPartitionRows = 5'000;
    config.groupbyMaxPartitionBytes = 1'048'576;
    EXPECT_EQ(configuredPartitionRowLimit(), 5'000);
    const auto options = configuredPartitionOptions("7", 1'000);
    EXPECT_EQ(options.maxRowsPerLeaf, 1'000);
    EXPECT_EQ(options.maxBytesPerLeaf, 1'048'576);
  }
}

// cuDF hashes a nested key differently when its batch has nulls, so routing
// could put a key in two buckets. Nested keys are rejected instead.
TEST_F(PartitionedBufferedStateTest, deviceRoutingRejectsNestedKeys) {
  HashRouting routing;
  routing.keyIndices = {0};
  routing.seed = PartitionedBufferedState::kDefaultHashSeed;
  routing.numBuckets = 16;
  routing.bucketBounds = {0, 8, 16};

  const std::vector<VectorPtr> keys = {
      makeArrayVectorFromJson<int64_t>({"[1, 2]", "[3]"}),
      makeRowVector({makeFlatVector<int64_t>({1, 2})}),
  };
  for (const auto& key : keys) {
    SCOPED_TRACE(key->type()->toString());
    auto row = makeRowVector({"c0"}, {key});
    auto stream = cudfGlobalStreamPool().get_stream();
    auto table =
        with_arrow::toCudfTable(row, pool_.get(), stream, get_output_mr());
    stream.sync();

    VELOX_ASSERT_THROW(
        partitionByHashRouting(table->view(), routing, stream, get_output_mr()),
        "Aggregation state with ARRAY or ROW keys cannot be split into hash "
        "partitions");
  }
}

TEST_F(PartitionedBufferedStateTest, routedChunksShareTheSizeOfTheirTable) {
  std::vector<int64_t> keys(1'000);
  std::iota(keys.begin(), keys.end(), 0);
  auto input = makeChunk(keys);

  HashRouting routing;
  routing.keyIndices = {0};
  routing.seed = PartitionedBufferedState::kDefaultHashSeed;
  routing.numBuckets = 16;
  routing.bucketBounds = {0, 4, 8, 12, 16};
  const auto chunks = routeChunkByHash(input, routing, get_output_mr());
  ASSERT_EQ(chunks.size(), 4);

  const auto tableBytes = chunks[0].table->alloc_size();
  ASSERT_GT(tableBytes, 0);
  size_t numRows = 0;
  uint64_t numBytes = 0;
  for (const auto& chunk : chunks) {
    ASSERT_GT(chunk.size(), 0);
    EXPECT_EQ(chunk.table, chunks[0].table);
    // Each chunk's size is its share of the table by rows.
    EXPECT_NEAR(
        chunk.flatSize,
        static_cast<double>(tableBytes) * chunk.size() / keys.size(),
        1);
    numRows += chunk.size();
    numBytes += chunk.flatSize;
  }
  EXPECT_EQ(numRows, keys.size());
  EXPECT_LE(numBytes, tableBytes);
}

TEST_F(PartitionedBufferedStateTest, releaseChunkCopiesWhatItDoesNotOwn) {
  // The vector of an owned chunk is returned as it is.
  auto vector = makeCudfVector({1, 2});
  EXPECT_EQ(
      releaseChunk(makeOwnedChunk(vector), pool_.get(), rowType_), vector);
  EXPECT_EQ(releaseChunk(InputChunk{}, pool_.get(), rowType_), nullptr);

  {
    // A borrowed chunk gives a copy of the columns it selects, in its order,
    // and not the vector it reads them from.
    auto row = makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<int64_t>({10, 20}), makeFlatVector<int64_t>({1, 2})});
    const auto stream = cudfGlobalStreamPool().get_stream();
    auto table =
        with_arrow::toCudfTable(row, pool_.get(), stream, get_output_mr());
    stream.sync();
    auto borrowedFrom = std::make_shared<CudfVector>(
        pool_.get(),
        asRowType(row->type()),
        row->size(),
        std::move(table),
        stream);
    auto borrowed = makeBorrowedChunk(
        borrowedFrom, borrowedFrom->getTableView().select({1}), stream);
    auto released = releaseChunk(std::move(borrowed), pool_.get(), rowType_);
    EXPECT_NE(released, borrowedFrom);
    EXPECT_EQ(released->getTableView().num_columns(), 1);
    EXPECT_THAT(toKeys(released), testing::ElementsAre(1, 2));
  }

  std::vector<int64_t> keys(1'000);
  std::iota(keys.begin(), keys.end(), 0);
  auto input = makeChunk(keys);

  HashRouting routing;
  routing.keyIndices = {0};
  routing.seed = PartitionedBufferedState::kDefaultHashSeed;
  routing.numBuckets = 16;
  routing.bucketBounds = {0, 4, 8, 12, 16};
  auto chunks = routeChunkByHash(input, routing, get_output_mr());
  ASSERT_EQ(chunks.size(), 4);
  ASSERT_GT(chunks[0].size(), 0);
  ASSERT_LT(chunks[0].size(), keys.size() / 2);
  const auto expected = toKeys(chunks[0]);

  // The table stays allocated while one of its slices is held.
  chunks.resize(1);
  const auto bytesWithTable = cudfAllocatedBytes();
  ASSERT_GT(bytesWithTable, 0);

  auto copy = releaseChunk(std::move(chunks[0]), pool_.get(), rowType_);
  chunks.clear();
  EXPECT_EQ(toKeys(copy), expected);
  // The copy takes less than half of what the table took, so at least half
  // of the table's 8'000 bytes is free again.
  EXPECT_LE(cudfAllocatedBytes(), bytesWithTable - 4'000);
}

// A caller releases the tables it passed in as soon as a concatenation
// throws, so by then nothing on the stream of the concatenation may still
// read them.
TEST_F(PartitionedBufferedStateTest, failedConcatenationWaitsForItsStream) {
  auto left = makeChunk({1, 2});
  auto right = makeChunk({3, 4});
  const std::vector<cudf::table_view> views{left.view, right.view};
  const std::vector<cuda::stream_ref> inputStreams{left.stream, right.stream};
  const auto stream = left.stream;

  // Fails every allocation.
  rmm::mr::limiting_resource_adaptor outOfMemory{get_output_mr(), 0};

  // Stands for a copy that the concatenation queued before it failed.
  std::atomic_bool streamIdle{false};
  ASSERT_EQ(
      cudaLaunchHostFunc(
          stream.get(),
          [](void* idle) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            static_cast<std::atomic_bool*>(idle)->store(true);
          },
          &streamIdle),
      cudaSuccess);
  EXPECT_THROW(
      concatenateViews(views, inputStreams, stream, outOfMemory),
      rmm::out_of_memory);
  EXPECT_TRUE(streamIdle);
  // 'streamIdle' must outlive the queued function.
  stream.sync();
}

// A leaf that gets one row of a batch must not keep the routed table of the
// whole batch allocated, so the tables that routing makes are gone when
// addInput() returns.
TEST_F(PartitionedBufferedStateTest, routedTablesAreReleasedWithEveryInput) {
  auto factory = std::make_unique<TableStateFactory>(pool_.get(), rowType_);
  auto state = makeState(*factory, {.maxRowsPerLeaf = 1'000, .numBuckets = 16});

  HashRouting halves;
  halves.keyIndices = {0};
  halves.seed = PartitionedBufferedState::kDefaultHashSeed;
  halves.numBuckets = 16;
  halves.bucketBounds = {0, 8, 16};
  const auto keys = keysByTarget(10'000, halves);
  auto take = [&](int32_t half, size_t begin, size_t end) {
    VELOX_CHECK_LE(end, keys[half].size());
    return std::vector<int64_t>(
        keys[half].begin() + begin, keys[half].begin() + end);
  };
  auto concat = [](std::vector<int64_t> left,
                   const std::vector<int64_t>& right) {
    left.insert(left.end(), right.begin(), right.end());
    return left;
  };

  // Splits into the buckets [0, 8) and [8, 16) with 600 rows each. The split
  // routes the rows of the batch, and both leaves start with a slice of
  // their table.
  state.addInput(makeChunk(concat(take(0, 0, 600), take(1, 0, 600))));
  ASSERT_EQ(state.numLeaves(), 2);
  EXPECT_EQ(factory->numRoutedTables(), 1);
  EXPECT_EQ(factory->numLiveRoutedTables(), 0);

  // The first leaf merges its 200 rows, and the second gets nothing.
  state.addInput(makeChunk(take(0, 600, 800)));
  // The second leaf gets one row of a batch of 201.
  state.addInput(makeChunk(concat(take(0, 800, 1'000), take(1, 600, 601))));
  EXPECT_EQ(state.numLeaves(), 2);
  EXPECT_EQ(factory->numRoutedTables(), 3);
  EXPECT_EQ(factory->numLiveRoutedTables(), 0);

  auto outputs = drainAll(state);
  std::vector<size_t> numRows;
  for (const auto& output : outputs) {
    numRows.push_back(output.size());
  }
  EXPECT_THAT(numRows, testing::UnorderedElementsAre(1'000, 601));
}

TEST_F(PartitionedBufferedStateTest, stateMustNotKeepSliceOfRoutedTable) {
  auto factory = std::make_unique<TableStateFactory>(pool_.get(), rowType_);
  factory->setKeepsSlices();
  auto state = makeState(*factory, {.maxRowsPerLeaf = 4, .numBuckets = 16});

  HashRouting halves;
  halves.keyIndices = {0};
  halves.seed = PartitionedBufferedState::kDefaultHashSeed;
  halves.numBuckets = 16;
  halves.bucketBounds = {0, 8, 16};
  const auto keys = keysByTarget(100, halves);
  ASSERT_GE(keys[0].size(), 3);
  ASSERT_GE(keys[1].size(), 2);

  state.addInput(makeChunk({keys[0][0], keys[0][1], keys[1][0], keys[1][1]}));
  ASSERT_EQ(state.numLeaves(), 1);
  // The fifth row splits the leaf into the buckets [0, 8) and [8, 16). The
  // first leaf merges the row. The second keeps its slice of the leaf's rows.
  VELOX_ASSERT_THROW(
      state.addInput(makeChunk({keys[0][2]})),
      "A buffered state kept a slice of a routed table");
}

TEST_F(PartitionedBufferedStateTest, deviceRoutingKeepsKeysTogether) {
  constexpr size_t kMaxRowsPerLeaf = 64;
  auto factory = std::make_unique<TableStateFactory>(pool_.get(), rowType_);
  auto state = makeState(*factory, {.maxRowsPerLeaf = kMaxRowsPerLeaf});

  // 300 distinct keys, each seen three or four times across the batches.
  size_t numRows = 0;
  for (int64_t batch = 0; batch < 10; ++batch) {
    std::vector<int64_t> keys(100);
    for (int64_t i = 0; i < 100; ++i) {
      keys[i] = (batch * 37 + i * 7) % 300;
    }
    numRows += keys.size();

    factory->resetRouteCounters();
    const auto leavesBefore = state.numLeaves();
    state.addInput(makeChunk(keys));
    if (leavesBefore > 1 && state.numLeaves() == leavesBefore) {
      // No leaf split, so the batch was partitioned exactly once.
      EXPECT_EQ(factory->numRouteCalls(), 1);
      EXPECT_EQ(factory->numRoutedRows(), keys.size());
    }
  }
  EXPECT_GE(state.numLeaves(), numRows / kMaxRowsPerLeaf);

  std::unordered_map<int64_t, size_t> outputOfKey;
  size_t numOutputRows = 0;
  size_t numOutputs = 0;
  while (auto output = state.drainNextOutput()) {
    EXPECT_LE(output->size(), kMaxRowsPerLeaf);
    for (auto key : toKeys(output)) {
      auto [it, inserted] = outputOfKey.emplace(key, numOutputs);
      EXPECT_EQ(it->second, numOutputs) << "key " << key << " is in two leaves";
    }
    numOutputRows += output->size();
    ++numOutputs;
  }
  EXPECT_EQ(numOutputRows, numRows);
  EXPECT_EQ(outputOfKey.size(), 300);
  EXPECT_GE(numOutputs, numRows / kMaxRowsPerLeaf);
  EXPECT_TRUE(state.empty());
}

TEST_F(PartitionedBufferedStateTest, flushableStateEmitsAtEnd) {
  auto factory = std::make_unique<TableStateFactory>(pool_.get(), rowType_);
  FlushableBufferedState state(
      factory.get(), 10, std::numeric_limits<uint64_t>::max());

  EXPECT_TRUE(state.empty());
  EXPECT_EQ(state.getOutput(false).vector, nullptr);

  state.addInput(makeChunk({1, 2}), 2);

  EXPECT_FALSE(state.empty());
  EXPECT_EQ(state.getOutput(false).vector, nullptr);

  auto output = state.getOutput(true);
  ASSERT_NE(output.vector, nullptr);
  EXPECT_EQ(output.numInputRows, 2);

  auto keys = toKeys(output.vector);
  std::sort(keys.begin(), keys.end());
  EXPECT_EQ(keys, (std::vector<int64_t>{1, 2}));
  EXPECT_TRUE(state.empty());
  EXPECT_EQ(state.getOutput(true).vector, nullptr);
}

TEST_F(PartitionedBufferedStateTest, flushableStateFlushesBeforeRowLimitMerge) {
  auto factory = std::make_unique<TableStateFactory>(pool_.get(), rowType_);
  FlushableBufferedState state(
      factory.get(), 3, std::numeric_limits<uint64_t>::max());

  state.addInput(makeChunk({1, 2}), 2);
  state.addInput(makeChunk({3, 4, 5}), 3);

  EXPECT_FALSE(state.empty());

  // The first state left before the second input was added, so only the rows
  // of the first input count as its input.
  auto firstOutput = state.getOutput(false);
  ASSERT_NE(firstOutput.vector, nullptr);
  EXPECT_EQ(firstOutput.numInputRows, 2);
  auto firstKeys = toKeys(firstOutput.vector);
  std::sort(firstKeys.begin(), firstKeys.end());
  EXPECT_EQ(firstKeys, (std::vector<int64_t>{1, 2}));

  EXPECT_FALSE(state.empty());
  EXPECT_EQ(state.getOutput(false).vector, nullptr);

  auto secondOutput = state.getOutput(true);
  ASSERT_NE(secondOutput.vector, nullptr);
  EXPECT_EQ(secondOutput.numInputRows, 3);
  auto secondKeys = toKeys(secondOutput.vector);
  std::sort(secondKeys.begin(), secondKeys.end());
  EXPECT_EQ(secondKeys, (std::vector<int64_t>{3, 4, 5}));
  EXPECT_TRUE(state.empty());
}

// An input batch that leaves nothing to buffer still counts as input of the
// state that is flushed next.
TEST_F(PartitionedBufferedStateTest, flushableStateCountsInputWithoutRows) {
  auto factory = std::make_unique<TableStateFactory>(pool_.get(), rowType_);
  FlushableBufferedState state(
      factory.get(), 10, std::numeric_limits<uint64_t>::max());

  state.addInput(InputChunk{}, 5);
  EXPECT_TRUE(state.empty());
  state.addInput(makeChunk({1, 2}), 2);

  auto output = state.getOutput(true);
  ASSERT_NE(output.vector, nullptr);
  EXPECT_EQ(output.numInputRows, 7);
}

} // namespace
} // namespace facebook::velox::cudf_velox
