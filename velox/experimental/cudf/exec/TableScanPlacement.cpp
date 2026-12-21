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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSource.h"
#include "velox/experimental/cudf/connectors/hive/iceberg/CudfIcebergConnector.h"
#include "velox/experimental/cudf/exec/TableScanPlacement.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/memory/Memory.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/expression/Expr.h"

namespace facebook::velox::cudf_velox {
namespace {

bool reject(std::string* reason, std::string message) {
  if (reason != nullptr) {
    *reason = std::move(message);
  }
  return false;
}

// Returns whether legacy_cast leaves a cast from 'source' to 'target' as is: a
// cast between BOOLEAN, integer, REAL, DOUBLE, DECIMAL and DATE types, or from
// VARCHAR to DATE or DECIMAL.
// NOTE: The list is short on purpose. legacy_cast changes how a VARCHAR parses
// as a TIMESTAMP, how a TIMESTAMP, REAL or DOUBLE prints as a VARCHAR, and
// whether a VARCHAR with non-ASCII characters casts to an integer.
bool isLegacyCastIndependent(const TypePtr& source, const TypePtr& target) {
  const auto isNumberOrDate = [](const TypePtr& type) {
    return type->isDate() || type->isDecimal() ||
        (std::string_view(type->name()) == type->kindName() &&
         (type->isBoolean() || type->isTinyint() || type->isSmallint() ||
          type->isInteger() || type->isBigint() || type->isReal() ||
          type->isDouble()));
  };
  if (source->isVarchar()) {
    return target->isDate() || target->isDecimal();
  }
  return isNumberOrDate(source) && isNumberOrDate(target);
}

// Returns whether 'expr' holds a CAST or TRY_CAST that legacy_cast may change.
bool containsLegacyCastDependentCast(const core::TypedExprPtr& expr) {
  if (expr->isCastKind() &&
      !isLegacyCastIndependent(expr->inputs().at(0)->type(), expr->type())) {
    return true;
  }
  return std::any_of(
      expr->inputs().begin(), expr->inputs().end(), [](const auto& input) {
        return containsLegacyCastDependentCast(input);
      });
}

// Calls 'ask' with a ConnectorQueryCtx for the scan of 'node' in a plan that
// has no task yet. It carries what the connector's check reads from one: the
// session properties of the catalog, the session timezone settings and an
// expression evaluator. The check folds the remaining filter, which takes an
// evaluator and a pool. 'queryCtx' is const, so the evaluator runs on a
// private QueryCtx with the same QueryConfig.
template <typename TAsk>
auto withConnectorQueryCtx(
    const core::TableScanNode& node,
    const core::QueryCtx& queryCtx,
    TAsk&& ask) {
  const auto pool = memory::memoryManager()->addLeafPool();
  const auto evaluatorQueryCtx = core::QueryCtx::create(
      nullptr, core::QueryConfig{queryCtx.queryConfig().rawConfigsCopy()});
  const auto connectorQueryCtx =
      velox::connector::ConnectorQueryCtx::Builder()
          .operatorPool(pool.get())
          .sessionProperties(queryCtx.connectorSessionProperties(
              node.tableHandle()->connectorId()))
          .expressionEvaluator(
              std::make_unique<exec::SimpleExpressionEvaluator>(
                  evaluatorQueryCtx.get(), pool.get()))
          .queryId(queryCtx.queryId())
          .planNodeId(node.id())
          .sessionTimezone(queryCtx.queryConfig().sessionTimezone())
          .adjustTimestampToTimezone(
              queryCtx.queryConfig().adjustTimestampToTimezone())
          .build();
  return ask(*connectorQueryCtx);
}

} // namespace

std::optional<std::string> tableScanCannotReadReason(
    const core::TableScanNode& node,
    const velox::connector::ConnectorQueryCtx& connectorQueryCtx,
    const core::QueryCtx& queryCtx) {
  const auto& connectorId = node.tableHandle()->connectorId();
  // The query-scoped lookup, which is the one TableScan uses: a query may
  // override the catalog's connector.
  const auto scanConnector =
      velox::connector::ConnectorRegistry::tryGet(queryCtx, connectorId);
  if (!std::dynamic_pointer_cast<connector::hive::CudfHiveConnector>(
          scanConnector) &&
      !std::dynamic_pointer_cast<
          connector::hive::iceberg::CudfIcebergConnector>(scanConnector)) {
    return fmt::format(
        "Connector is not CudfHiveConnector or CudfIcebergConnector: {}",
        connectorId);
  }
  return connector::hive::CudfHiveDataSource::cannotReadReason(
      node.outputType(), node.tableHandle(), connectorQueryCtx);
}

std::optional<std::string> tableScanCannotReadReason(
    const core::TableScanNode& node,
    const core::QueryCtx& queryCtx) {
  return withConnectorQueryCtx(
      node, queryCtx, [&](const auto& connectorQueryCtx) {
        return tableScanCannotReadReason(node, connectorQueryCtx, queryCtx);
      });
}

void checkTableScanReadsOnCpu(
    const core::TableScanNode& node,
    const std::optional<std::string>& cannotReadReason) {
  VELOX_USER_CHECK(
      cannotReadReason.has_value(),
      "cudf.enabled must be false in the connector session properties of "
      "each catalog a query reads when cuDF is disabled for the query: {}",
      node.tableHandle()->connectorId());
}

bool isGpuTableScan(
    const core::TableScanNode& node,
    const velox::connector::ConnectorQueryCtx& connectorQueryCtx,
    const core::QueryCtx& queryCtx,
    std::string* reason) {
  if (auto cannotRead =
          tableScanCannotReadReason(node, connectorQueryCtx, queryCtx)) {
    return reject(
        reason,
        fmt::format("TableScan is not read on the GPU: {}", *cannotRead));
  }

  // TODO: Remove this check once the data source folds with the session
  // QueryConfig (facebookincubator/velox#19476).
  const auto hiveTableHandle =
      std::dynamic_pointer_cast<const velox::connector::hive::HiveTableHandle>(
          node.tableHandle());
  VELOX_CHECK_NOT_NULL(hiveTableHandle);
  const auto& remainingFilter = hiveTableHandle->remainingFilter();
  if (queryCtx.queryConfig().isLegacyCast() && remainingFilter &&
      containsLegacyCastDependentCast(remainingFilter)) {
    VELOX_UNSUPPORTED(
        "Remaining filter with a cast that legacy_cast may change is not supported by the cuDF data source: {}",
        remainingFilter->toString());
  }
  return true;
}

bool isGpuTableScan(
    const core::TableScanNode& node,
    const core::QueryCtx& queryCtx,
    std::string* reason) {
  return withConnectorQueryCtx(
      node, queryCtx, [&](const auto& connectorQueryCtx) {
        return isGpuTableScan(node, connectorQueryCtx, queryCtx, reason);
      });
}

bool isIndexLookupSource(const core::PlanNode& node, size_t sourceIndex) {
  return sourceIndex == 1 &&
      dynamic_cast<const core::IndexLookupJoinNode*>(&node) != nullptr;
}

} // namespace facebook::velox::cudf_velox
