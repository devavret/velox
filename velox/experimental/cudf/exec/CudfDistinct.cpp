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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CudfDistinct.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"

#include "velox/exec/Aggregate.h"
#include "velox/exec/HashAggregation.h"
#include "velox/exec/HashAggregationStatNames.h"

#include <cudf/stream_compaction.hpp>

namespace facebook::velox::cudf_velox {

// Creates the buffered states of a distinct. A state keeps keys in cuDF
// tables, and a chunk holds the grouping keys in output order.
//
// A final or single step only buffers the chunks of a state. Their duplicates
// are removed when the state would pass a limit and when it is finalized, so
// that keys which fit in the limits cost one concatenate and distinct, however
// many batches they arrive in. A partial or intermediate step removes the
// duplicates with every batch, since it flushes on the size of the keys that
// are left.
class CudfDistinct::DistinctStateFactory final : public BufferedStateFactory {
 public:
  explicit DistinctStateFactory(CudfDistinct& owner) : owner_(owner) {}

  // Returns the grouping key columns of a chunk.
  std::vector<cudf::size_type> keyIndices() const {
    return std::vector<cudf::size_type>(
        owner_.groupingKeyOutputChannels_.begin(),
        owner_.groupingKeyOutputChannels_.end());
  }

  // Returns the key columns of one input batch of the operator. The chunk
  // borrows them from the batch. When the operator ignores null keys and the
  // batch has some, the chunk owns a copy of the rows whose keys are all set
  // instead, and is empty when there is no such row.
  InputChunk prepareInput(CudfVectorPtr rawInput) {
    const auto stream = rawInput->stream();
    const auto keys = rawInput->getTableView().select(
        owner_.groupingKeyInputChannels_.begin(),
        owner_.groupingKeyInputChannels_.end());
    if (!owner_.ignoreNullKeys_ || !cudf::has_nulls(keys)) {
      return makeBorrowedChunk(std::move(rawInput), keys, stream);
    }

    auto keysWithoutNulls = cudf::drop_nulls(
        keys, keyIndices(), stream, withTempMr(get_output_mr()));
    const auto numRows = keysWithoutNulls->num_rows();
    if (numRows == 0) {
      return InputChunk{};
    }
    return makeOwnedChunk(
        std::make_shared<CudfVector>(
            owner_.pool(),
            owner_.outputType_,
            numRows,
            std::move(keysWithoutNulls),
            stream));
  }

  std::unique_ptr<BufferedState> create(InputChunk input) override {
    auto state = std::make_unique<State>(owner_);
    state->add(std::move(input));
    if (state->numRows() == 0) {
      return nullptr;
    }
    return state;
  }

  std::unique_ptr<BufferedState> restore(InputChunk rows) override {
    return std::make_unique<State>(owner_, std::move(rows));
  }

 private:
  class State final : public BufferedState {
   public:
    explicit State(CudfDistinct& owner) : owner_(owner) {}

    // Makes a state of 'keys', which are all different.
    State(CudfDistinct& owner, InputChunk keys) : owner_(owner) {
      append(std::move(keys));
      merged_ = true;
    }

    void add(InputChunk input) override {
      append(std::move(input));
      if (owner_.isPartialOutput_) {
        merge();
      }
    }

    size_t numRows() const override {
      return rows_;
    }

    uint64_t flatSize() const override {
      return flatSize_;
    }

    bool compact() override {
      if (merged_) {
        return false;
      }
      merge();
      return true;
    }

    InputChunk takeRows() override {
      merge();
      return chunks_.empty() ? InputChunk{} : std::move(chunks_.front());
    }

    CudfVectorPtr finalize() override {
      return releaseChunk(takeRows(), owner_.pool(), owner_.outputType_);
    }

   private:
    void append(InputChunk chunk) {
      if (chunk.table) {
        // A slice of a routed table is copied, so that the table of a batch
        // can be released while the keys wait to be merged.
        chunk = makeOwnedChunk(
            releaseChunk(std::move(chunk), owner_.pool(), owner_.outputType_));
      }
      rows_ += chunk.size();
      flatSize_ += chunk.flatSize;
      chunks_.push_back(std::move(chunk));
      merged_ = false;
    }

    // Replaces the chunks by one chunk that holds every key once.
    void merge() {
      if (merged_) {
        return;
      }
      VELOX_CHECK(!chunks_.empty());

      auto stream = chunks_.front().stream;
      CudfVectorPtr keys;
      if (chunks_.size() == 1) {
        keys = owner_.getDistinctKeys(chunks_.front().view, stream);
        chunks_.clear();
      } else {
        std::vector<cudf::table_view> views;
        std::vector<cuda::stream_ref> inputStreams;
        views.reserve(chunks_.size());
        inputStreams.reserve(chunks_.size());
        for (const auto& chunk : chunks_) {
          views.push_back(chunk.view);
          inputStreams.push_back(chunk.stream);
        }
        auto concatenatedTable =
            concatenateViews(views, inputStreams, stream, get_temp_mr());
        // The concatenation owns a replacement for the chunks. Release them
        // before the distinct allocates its working and output buffers.
        // concatenateViews() made the chunks' streams wait for the
        // concatenation, so the frees cannot race the copy.
        chunks_.clear();
        keys = owner_.getDistinctKeys(concatenatedTable->view(), stream);
      }

      rows_ = 0;
      flatSize_ = 0;
      if (keys) {
        append(makeOwnedChunk(std::move(keys)));
      }
      merged_ = true;
    }

    CudfDistinct& owner_;
    // The keys of the state. When 'merged_' is set, this is one chunk that
    // holds every key once. Otherwise the chunks may repeat keys.
    std::vector<InputChunk> chunks_;
    bool merged_{false};
    // Totals over 'chunks_'.
    size_t rows_{0};
    uint64_t flatSize_{0};
  };

  CudfDistinct& owner_;
};

CudfDistinct::CudfDistinct(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<core::AggregationNode const> const& aggregationNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          aggregationNode->outputType(),
          aggregationNode->id(),
          std::string{"CudfDistinct"} +
              std::string{
                  core::AggregationNode::toName(aggregationNode->step())},
          nvtx3::rgb{34, 139, 34}, // Forest Green
          NvtxMethodFlag::kAddInput | NvtxMethodFlag::kGetOutput,
          std::nullopt,
          aggregationNode),
      aggregationNode_(aggregationNode),
      ignoreNullKeys_(aggregationNode->ignoreNullKeys()),
      isPartialOutput_(
          exec::isPartialOutput(aggregationNode->step()) &&
          !hasFinalAggs(aggregationNode->aggregates())),
      maxPartialAggregationMemoryUsage_(
          driverCtx->queryConfig().maxPartialAggregationMemoryUsage()) {}

void CudfDistinct::initialize() {
  Operator::initialize();

  setupGroupingKeyChannelProjections(
      *aggregationNode_, groupingKeyInputChannels_, groupingKeyOutputChannels_);

  distinctStates_ = std::make_unique<DistinctStateFactory>(*this);
  if (isPartialOutput_) {
    flushableBufferedState_ = std::make_unique<FlushableBufferedState>(
        distinctStates_.get(),
        configuredPartitionRowLimit(),
        maxPartialAggregationMemoryUsage_);
  } else {
    partitionedBufferedState_ = std::make_unique<PartitionedBufferedState>(
        distinctStates_.get(),
        distinctStates_->keyIndices(),
        PartitionedBufferedState::hashRouter(),
        configuredPartitionOptions(
            planNodeId(), configuredPartitionRowLimit()));
  }

  aggregationNode_.reset();
}

void CudfDistinct::doAddInput(RowVectorPtr input) {
  if (input->size() == 0) {
    return;
  }
  auto cudfInput = std::dynamic_pointer_cast<cudf_velox::CudfVector>(input);
  VELOX_CHECK_NOT_NULL(cudfInput);

  const auto numInputRows = cudfInput->size();
  auto keys = distinctStates_->prepareInput(std::move(cudfInput));
  if (isPartialOutput_) {
    flushableBufferedState_->addInput(std::move(keys), numInputRows);
  } else {
    partitionedBufferedState_->addInput(std::move(keys));
  }
}

CudfVectorPtr CudfDistinct::getDistinctKeys(
    cudf::table_view tableView,
    cuda::stream_ref stream) {
  auto result = cudf::distinct(
      tableView,
      {groupingKeyOutputChannels_.begin(), groupingKeyOutputChannels_.end()},
      cudf::duplicate_keep_option::KEEP_FIRST,
      cudf::null_equality::EQUAL,
      cudf::nan_equality::ALL_EQUAL,
      stream,
      withTempMr(get_output_mr()));

  auto numRows = result->num_rows();

  // velox expects nullptr instead of a table with 0 rows
  if (numRows == 0) {
    return nullptr;
  }

  return std::make_shared<cudf_velox::CudfVector>(
      pool(), outputType_, numRows, std::move(result), stream);
}

RowVectorPtr CudfDistinct::doGetOutput() {
  if (finished_) {
    return nullptr;
  }

  if (isPartialOutput_) {
    if (auto output = flushableBufferedState_->getOutput(noMoreInput_);
        output.vector) {
      recordPartialFlushStats(output, *stats_.wlock());
      return output.vector;
    }
    if (noMoreInput_) {
      finished_ = true;
    }
    return nullptr;
  }

  if (!noMoreInput_) {
    // A final or single step waits for all of its input, so that every key
    // is returned once.
    return nullptr;
  }

  auto output = partitionedBufferedState_->drainNextOutput();
  if (!output) {
    finished_ = true;
  }
  return output;
}

void CudfDistinct::doNoMoreInput() {
  Operator::noMoreInput();
  if (partitionedBufferedState_) {
    recordStatePartitionsStat(*partitionedBufferedState_, *stats_.wlock());
  }
}

void CudfDistinct::doClose() {
  // The buffered states refer to their factory, so drop them first.
  flushableBufferedState_.reset();
  partitionedBufferedState_.reset();
  distinctStates_.reset();
  Operator::close();
}

bool CudfDistinct::isFinished() {
  return finished_;
}

CudfDistinct::~CudfDistinct() = default;

} // namespace facebook::velox::cudf_velox
