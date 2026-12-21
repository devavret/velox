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

#include "velox/core/PlanNode.h"
#include "velox/core/QueryCtx.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox {

/// The kind of vectors a plan node takes or produces: Velox vectors in host
/// memory or cuDF vectors in GPU memory.
enum class VectorRepresentation { kVelox, kCudf };

/// Describes the implementation selected by a cuDF plan node, independently
/// of whether its operator launches GPU kernels.
struct CudfPlanNodeTraits {
  /// What the node takes from each source, in source order.
  std::vector<VectorRepresentation> inputs;
  /// What the node produces. Empty for a terminal sink.
  std::optional<VectorRepresentation> output;
};

/// Base class of plan nodes that run cuDF operators. Applications may also
/// implement it for their own nodes, or register a CudfPlanNodeDescriptor for
/// an existing node class. Neither interface chooses a replacement
/// implementation for the application's node.
class CudfPlanNode : public core::PlanNode {
 public:
  using PlanNode::PlanNode;

  /// cuDF plan nodes cannot be serialized yet. Throws rather than writing
  /// only the name, ID and sources that the base class knows.
  folly::dynamic serialize() const override {
    VELOX_UNSUPPORTED("cuDF plan node is not serializable: {}", name());
  }

  /// Returns what this node takes from each source and what it produces.
  virtual CudfPlanNodeTraits cudfTraits() const = 0;

  /// Returns the same operation with the supplied sources. Retains
  /// its ID, dynamic type, expressions, and declared output schema. Each
  /// source must have the type of the source it replaces: the node was checked
  /// against those types when it was built. A node over other input types is a
  /// new node.
  virtual core::PlanNodePtr withSources(
      std::vector<core::PlanNodePtr> sources) const = 0;

  /// Returns why this node cannot run with the session settings of
  /// 'queryCtx', or std::nullopt if it can. For example, a cast from VARCHAR
  /// cannot run on cuDF under legacy_cast. The constructor of a node checks
  /// the rules that need no session, so this covers the rest. The plan
  /// rewriter, the cuDF driver adapter and validateCudfPlan() all ask here,
  /// and the operators do not decide again. A plan is valid for the session
  /// it is checked with, which has to be the one the task runs with.
  virtual std::optional<std::string> unsupportedReasonForSession(
      const core::QueryCtx& /*queryCtx*/) const {
    return std::nullopt;
  }

  /// Returns the expressions whose values this node hashes, compares or
  /// sorts by: grouping, join, sorting and partition keys, and a join filter.
  /// cuDF compares the physical value, so a node with a key of a type that
  /// provides custom comparison cannot run. The plan rewriter, the cuDF
  /// driver adapter and validateCudfPlan() check the keys through
  /// detail::unsupportedReasonForSession().
  virtual std::vector<core::TypedExprPtr> comparisonKeys() const {
    return {};
  }
};

/// Supplies representation and rebuilding support for nodes owned by another
/// library. Operator construction remains registered with LocalPlanner through
/// Operator::PlanNodeTranslator. Descriptors must be registered before
/// planning.
class CudfPlanNodeDescriptor {
 public:
  virtual ~CudfPlanNodeDescriptor() = default;

  /// Returns whether this descriptor describes 'node'.
  virtual bool canHandle(const core::PlanNode& node) const = 0;

  /// Returns what 'node' takes from each source and what it produces in the
  /// session of 'queryCtx'. For a class that derives from a core plan node,
  /// LocalPlanner builds the operator of the core class, and the traits must
  /// agree with what that operator takes and produces. Nothing checks this.
  virtual CudfPlanNodeTraits traits(
      const core::PlanNode& node,
      const core::QueryCtx& queryCtx) const = 0;

  /// Returns the operation of 'node' over 'sources'. The result must keep the
  /// ID, the dynamic type and the output schema of 'node'. Each source has the
  /// type of the source it replaces.
  virtual core::PlanNodePtr withSources(
      const core::PlanNodePtr& node,
      std::vector<core::PlanNodePtr> sources) const = 0;
};

/// Registers 'descriptor' under 'name'. Throws if the name is taken. The
/// contract of a CudfPlanNode takes precedence over a registered descriptor,
/// and descriptors are asked in registration order.
void registerCudfPlanNodeDescriptor(
    std::string name,
    std::shared_ptr<const CudfPlanNodeDescriptor> descriptor);

/// Removes the descriptor registered under 'name', if there is one.
void unregisterCudfPlanNodeDescriptor(const std::string& name);

/// Validates an engine-built or rewritten plan without changing it. A terminal
/// sink has no output and is independent of the requested task representation.
///
/// Checks that both ends of every edge agree on Velox or cuDF vectors. Also
/// asks each cuDF plan node whether it can run with the session settings of
/// 'queryCtx', through detail::unsupportedReasonForSession(). Pass the
/// QueryCtx that the task will run with.
///
/// Throws if the plan has a core::FixedPointNode, whose nested plans are not
/// sources and are not checked.
void validateCudfPlan(
    const core::PlanNodePtr& plan,
    const core::QueryCtx& queryCtx,
    VectorRepresentation taskOutput = VectorRepresentation::kVelox);

namespace detail {

/// Returns why the cuDF plan node 'node' cannot run with the session settings
/// of 'queryCtx', or std::nullopt if it can: a key of CudfPlanNode::
/// comparisonKeys() needs custom comparison, or CudfPlanNode::
/// unsupportedReasonForSession() has a reason. Constants are folded first, so
/// only the columns a key reads count. Checks the sorting keys of a
/// CudfLocalMergeNode too, which derives from the core node.
std::optional<std::string> unsupportedReasonForSession(
    const core::PlanNodePtr& node,
    const core::QueryCtx& queryCtx);

/// Returns the traits that 'node' declares, as a CudfPlanNode, a local
/// boundary node or through a registered descriptor. Returns std::nullopt for
/// any other node. Throws if the traits do not have one input per source.
std::optional<CudfPlanNodeTraits> customCudfPlanNodeTraits(
    const core::PlanNodePtr& node,
    const core::QueryCtx& queryCtx);

/// Returns what an exchange with 'transport' produces and what a partitioned
/// output with 'transport' takes. 'transport' is a core::TransportKind value.
VectorRepresentation transportRepresentation(std::string_view transport);

/// Checks the sources that replace those of 'node': as many as it has, none
/// null, each with the type of the source it replaces. The node was built and
/// checked against those types, and replacing its sources repeats none of that.
void checkReplacementSources(
    const core::PlanNode& node,
    const std::vector<core::PlanNodePtr>& sources);

/// Returns 'node' over 'sources', or 'node' itself when the sources are
/// unchanged. Throws if a source does not have the type of the source it
/// replaces, if nothing can rebuild the node, or if the result does not keep
/// its ID, dynamic type and output schema.
core::PlanNodePtr rebuildCustomCudfPlanNode(
    const core::PlanNodePtr& node,
    std::vector<core::PlanNodePtr> sources);

} // namespace detail

} // namespace facebook::velox::cudf_velox
