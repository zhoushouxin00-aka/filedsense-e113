"""Add missing ORB optimizer panels without replacing a user's W&B workspace.

Authentication is delegated to the already configured W&B SDK. This module never
reads credential files or records authentication headers. The GraphQL transport
is used without automatic mutation retry: an unknown write outcome is resolved
by one readback, never by replaying a stale workspace over concurrent edits.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping
import uuid


SECTION_ID = "orb-optimizer-attribution-v1"
QUERY = """query($entity:String!,$project:String!){
  viewer{username}
  project(name:$project,entityName:$entity){name allViews(viewType:"project-view"){
    edges{node{id name displayName type spec}}}}
}"""
MUTATION = """mutation($id:ID,$entityName:String,$projectName:String,$type:String,
  $name:String,$displayName:String,$spec:String){upsertView(input:{id:$id,
  entityName:$entityName,projectName:$projectName,type:$type,name:$name,
  displayName:$displayName,spec:$spec,createdUsing:WANDB_SDK}){view{id name} inserted}}
"""


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def diagnostic_panels() -> list[dict[str, Any]]:
    """Metrics are the names actually written by WandbLogger, including train/."""
    panels = []
    def panel(identifier: str, title: str, metrics: list[str], unit: str,
              *, norm_share: bool = False) -> None:
        config = {
            "chartTitle": title, "xAxis": "global_step", "startingXAxis": "global_step",
            "xAxisTitle": "Optimizer step", "yAxisTitle": unit,
            "metrics": metrics, "groupBy": "None", "aggregate": False,
            "groupArea": "none", "limit": 100, "ignoreOutliers": False,
            "smoothingType": "none", "smoothingWeight": 0,
            "showOriginalAfterSmoothing": False, "legendPosition": "south",
            "legendFields": ["run:displayName"], "yLogScale": False,
        }
        if norm_share:
            config.update(yAxisMin=0, yAxisMax=100)
        panels.append({"__id__": "orb-optimizer-" + identifier + "-v1",
                       "viewType": "Run History Line Plot", "isAuto": False,
                       "config": config})
    for namespace, name in (("optimizer_update", "固定实际预条件器"),
                            ("optimizer_shapley", "单步对照 Shapley")):
        panel(namespace + "-ef-norm", name + " · E/F 范数占比",
              [f"train/{namespace}/{term}_ef_norm_percent" for term in ("energy", "forces")],
              "E/F norm share (%)", norm_share=True)
        panel(namespace + "-ef-signed", name + " · E/F 合成更新有符号投影",
              [f"train/{namespace}/{term}_ef_signed_percent" for term in ("energy", "forces")],
              "Projection onto E+F update (%)")
    for namespace, label in (("optimizer_update", "Adam 联合更新"), ("optimizer_shapley_efs", "三项单步 Shapley")):
        panel(namespace + "-efs-norm", label + " · E/F/S 范数占比",
              [f"train/{namespace}/{term}_efs_norm_percent" for term in ("energy", "forces", "stress")],
              "Norm share within E/F/S (%)", norm_share=True)
        panel(namespace + "-efs-signed", label + " · E/F/S 有符号方向贡献",
              [f"train/{namespace}/{term}_efs_signed_percent" for term in ("energy", "forces", "stress")],
              "Projection onto E+F+S update (%)")
    panel("shapley-efs-ledger", "三项 Shapley · 完整更新账",
          [f"train/optimizer_shapley_efs/{term}_full_signed_percent" for term in ("energy", "forces", "stress", "background", "replay_residual")],
          "Projection onto actual full update (%)")
    terms = ("energy", "forces", "stress", "equigrad", "other_gradient",
             "history_momentum", "weight_decay", "rounding_residual")
    panel("update-full-ledger", "固定实际预条件器 · 完整更新有符号账",
          [f"train/optimizer_update/{term}_full_signed_percent" for term in terms],
          "Projection onto actual full update (%)")
    panel("shapley-full-ledger", "单步对照 Shapley · 完整更新有符号账",
          [f"train/optimizer_shapley/{term}_full_signed_percent"
           for term in ("energy", "forces", "background", "replay_residual")],
          "Projection onto actual full update (%)")
    panel("shapley-background-ledger", "单步对照 · B 背景更新内部有符号占比",
          [f"train/optimizer_shapley_background/{term}_full_signed_percent"
           for term in terms if term not in {"energy", "forces"}],
          "Projection onto background update (%)")
    panel("background-norm", "单步对照 · 背景更新范数",
          ["train/optimizer_shapley/background_update_norm"], "Parameter update L2 norm")
    panel("raw-gradient-efs", "原始加权梯度 · E/F/S 范数占比",
          [f"train/gradient_percent/{term}" for term in ("energy", "forces", "stress")],
          "Gradient norm share within E/F/S (%)", norm_share=True)
    panel("raw-gradient-all", "原始加权梯度 · E/F/S/EquiGrad 范数占比",
          [f"train/gradient_percent_all/{term}"
           for term in ("energy", "forces", "stress", "equigrad")],
          "Gradient norm share within E/F/S/EquiGrad (%)", norm_share=True)
    return panels


def empty_workspace() -> dict[str, Any]:
    """Minimal fresh project view; no source-project filters or run pins."""
    return {"vizExpanded": False, "libraryExpanded": True, "section": {
        "name": "", "version": 1, "openRunSet": 0, "openViz": True,
        "runSets": [{"id": "orb-project-runs", "name": "Run set", "enabled": True,
                     "runFeed": {"version": 2, "columnVisible": {"run:displayName": True},
                                 "columnOrder": ["run:displayName"], "pageSize": 20},
                     "search": {"query": ""}, "searchHistory": [],
                     "filters": {"filterFormat": "filterV2", "filters": []},
                     "grouping": [], "pinnedRunIds": [],
                     "sort": {"keys": [{"key": {"section": "run", "name": "createdAt"},
                                         "ascending": False}]},
                     "selections": {"root": 1, "bounds": [], "tree": []}}],
        "panelBankConfig": {"state": 0, "settings": {}, "sections": []},
        "panelBankSectionConfig": {"__id__": "orb-report-panels", "name": "Report Panels",
                                   "isOpen": False, "sorted": 0, "pinned": False, "panels": []},
        "customRunColors": {}, "customRunNames": {},
        "workspaceSettings": {"shouldAutoGeneratePanels": False},
    }}


def add_missing_panels(spec: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Add owned panels before the hidden bank, retaining all unrelated content."""
    proposed = copy.deepcopy(dict(spec))
    try:
        sections = proposed["section"]["panelBankConfig"]["sections"]
    except (KeyError, TypeError) as exc:
        raise ValueError("unsupported W&B workspace structure; no overwrite attempted") from exc
    if not isinstance(sections, list):
        raise ValueError("W&B panel sections must be a list")
    targets = [section for section in sections if section.get("__id__") == SECTION_ID]
    if len(targets) > 1:
        raise ValueError("duplicate optimizer section identity")
    expected = diagnostic_panels()
    owned_ids = {item["__id__"] for item in expected}
    existing = {}
    for section in sections:
        for item in section.get("panels", []):
            identifier = item.get("__id__")
            if identifier not in owned_ids:
                continue
            if identifier in existing:
                raise ValueError("duplicate optimizer panel identity; inspect workspace first")
            existing[identifier] = item
    missing = []
    for item in expected:
        previous = existing.get(item["__id__"])
        if previous is None:
            missing.append(item)
        elif (previous.get("viewType") != item["viewType"] or
              previous.get("config", {}).get("metrics") != item["config"]["metrics"]):
            raise ValueError("owned optimizer panel metrics changed; no overwrite attempted")
    if missing:
        if targets:
            target = targets[0]
            if target.get("isPanelsAuto") is not False:
                raise ValueError("optimizer section must be manual")
        else:
            target = {"__id__": SECTION_ID, "name": "Optimizer attribution",
                      "isOpen": True, "sorted": 0, "pinned": False,
                      "isPanelsAuto": False, "panels": [],
                      "flowConfig": {"rowsPerPage": 4, "columnsPerPage": 2},
                      "sectionSettings": {"linePlot": {"smoothingType": "none", "smoothingWeight": 0}}}
            sections.append(target)
        target["panels"].extend(missing)
    # Keep the special hidden bank after the owned visible section. Repair a
    # previously appended owned section without touching any other section or
    # its content, even if every optimizer panel is already present.
    owned_index = next((i for i, section in enumerate(sections)
                        if section.get("__id__") == SECTION_ID), None)
    hidden_index = next((i for i, section in enumerate(sections)
                         if section.get("name") == "Hidden Panels"), None)
    if owned_index is not None and hidden_index is not None and owned_index > hidden_index:
        sections.insert(hidden_index, sections.pop(owned_index))
    return proposed, [item["__id__"] for item in missing]


class _SdkGraphQL:
    def __init__(self, wandb_module: Any):
        # Api resolves the same runtime authentication as wandb.init. Never copy
        # its api_key into a file, returned receipt, or exception message.
        if not os.environ.get("WANDB_API_KEY"):
            raise RuntimeError("W&B layout requires the existing runtime WANDB_API_KEY")
        self.api = wandb_module.Api(timeout=30)

    def execute(self, query: str, variables: Mapping[str, Any]) -> Any:
        from wandb_gql import gql
        # The SDK's RetryingClient retries writes. Use its underlying transport
        # so an uncertain upsert is followed by readback, not a blind overwrite.
        client = getattr(self.api, "_base_client", None)
        if client is None:
            raise RuntimeError("W&B SDK lacks non-retrying GraphQL transport")
        return client.execute(gql(query), variable_values=dict(variables))


def _query_view(client: Any, entity: str, project: str, view_name: str | None):
    result = client.execute(QUERY, {"entity": entity, "project": project})
    if not isinstance(result, Mapping) or result.get("errors"):
        raise RuntimeError("W&B workspace query did not succeed")
    data = result.get("data", result)
    project_data = data.get("project")
    if not isinstance(project_data, Mapping):
        raise RuntimeError("W&B project must exist before adding panels")
    if view_name is None:
        username = data.get("viewer", {}).get("username")
        if not isinstance(username, str) or not username:
            raise RuntimeError("W&B viewer identity is unavailable")
        # W&B personal default views use the prefixed user identity, observed
        # independently of the public viewer.username (e.g. 1999czy).
        view_name = f"nw-nwuser{username}-w"
    matches = [edge["node"] for edge in project_data["allViews"]["edges"]
               if edge["node"]["name"] == view_name]
    if len(matches) > 1:
        raise RuntimeError("ambiguous W&B workspace identity")
    return view_name, matches[0] if matches else None


def ensure_optimizer_attribution_layout(
    *, entity: str, project: str, receipt_dir: Path, wandb_module: Any = None,
    client: Any = None, view_name: str | None = None, apply: bool = True,
) -> dict[str, Any]:
    """Idempotently install default-view panels; independently verify plotting later."""
    if not entity or not project:
        raise ValueError("explicit W&B entity/project are required for layout")
    if client is None:
        if wandb_module is None:
            import wandb as wandb_module
        client = _SdkGraphQL(wandb_module)
    view_name, before = _query_view(client, entity, project, view_name)
    original = json.loads(before["spec"]) if before is not None else empty_workspace()
    proposed, missing = add_missing_panels(original)
    old_sections = original["section"]["panelBankConfig"]["sections"]
    new_sections = proposed["section"]["panelBankConfig"]["sections"]
    old_owned_index = next((i for i, section in enumerate(old_sections)
                            if section.get("__id__") == SECTION_ID), None)
    new_owned_index = next((i for i, section in enumerate(new_sections)
                            if section.get("__id__") == SECTION_ID), None)
    receipt_dir = Path(receipt_dir)
    receipt_dir.mkdir(parents=True, exist_ok=True)
    token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    stem = receipt_dir / ("optimizer-layout-" + token)
    before_path = stem.with_name(stem.name + "-before.json")
    proposed_path = stem.with_name(stem.name + "-proposed.json")
    before_path.write_text(json.dumps(before, ensure_ascii=False, indent=2) + "\n")
    proposed_path.write_text(json.dumps(proposed, ensure_ascii=False, indent=2) + "\n")
    receipt = {"schema_version": 1, "entity": entity, "project": project,
               "view_name": view_name, "view_id": before["id"] if before else None,
               "before_sha256": digest(original), "proposed_sha256": digest(proposed),
               "added_panel_ids": missing, "before_path": str(before_path),
               "relocated_owned_section": old_owned_index is not None and old_owned_index != new_owned_index,
               "owned_section_index_before": old_owned_index,
               "owned_section_index_after": new_owned_index,
               "proposed_path": str(proposed_path), "applied": False,
               "api_readback_exact": False, "browser_verified": False,
               "history_verified": False, "existing_workspace_preserved": True}
    receipt_path = stem.with_name(stem.name + "-receipt.json")
    receipt["receipt_path"] = str(receipt_path)
    def record() -> None:
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    if not missing and digest(proposed) == digest(original):
        receipt.update(status="already-present", api_readback_exact=True)
        record()
        return receipt
    if not apply:
        receipt["status"] = "proposal-only"
        record()
        return receipt
    _, current = _query_view(client, entity, project, view_name)
    if ((current is None) != (before is None) or
        (current is not None and (current["id"] != before["id"] or
         digest(json.loads(current["spec"])) != digest(original)))):
        receipt["status"] = "concurrent-edit-no-write"
        record()
        raise RuntimeError("W&B workspace changed during preparation; no write attempted")
    variables = {"id": before["id"] if before else None, "entityName": entity,
                 "projectName": project, "type": before["type"] if before else "project-view",
                 "name": view_name, "displayName": before["displayName"] if before else "Workspace",
                 "spec": json.dumps(proposed, ensure_ascii=False, separators=(",", ":"))}
    receipt["status"] = "mutation-pending-readback-required"
    record()
    mutation_error = None
    try:
        result = client.execute(MUTATION, variables)
        if not isinstance(result, Mapping) or result.get("errors"):
            mutation_error = "GraphQLMutationError"
    except Exception as exc:
        mutation_error = type(exc).__name__
    # Also recover an uncertain outcome by reading once; never replay mutation.
    try:
        _, after = _query_view(client, entity, project, view_name)
    except Exception:
        receipt.update(status="unknown-write-outcome", mutation_error_type=mutation_error)
        record()
        raise RuntimeError("W&B layout write outcome is unknown; inspect receipt before retry") from None
    if (after is None or (before is not None and after["id"] != before["id"]) or
        digest(json.loads(after["spec"])) != digest(proposed)):
        receipt.update(status="readback-mismatch", mutation_error_type=mutation_error)
        record()
        raise RuntimeError("W&B layout readback differs; no mutation retry attempted")
    receipt.update(status="saved", applied=True, api_readback_exact=True,
                   view_id=after["id"], after_sha256=digest(json.loads(after["spec"])),
                   recovered_uncertain_write=mutation_error is not None)
    record()
    return receipt
