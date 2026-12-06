# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Model settings: ONE file per model family (`fitq/format/models/<name>.json`) that every stage reads (converter, bit plan,
card-memory figure, guards): what is specific to a model and not read from its own config.json lives there, nowhere
else.

What a settings file holds (format `fitq-model/1`; `converter/NEW_MODEL.md` says how to write one):
  match           model_type values of config.json this file is for (one file per model_type; `--model-settings FILE`
                  overrides the match); optional template_contains: strings the model's own chat template file
                  (chat_template.file in the model directory) must all contain, for a model whose config.json shares
                  its model_type with another file's model (Qwen3.8-27B = model_type qwen3_5 with Qwen3.8's template):
                  a file whose strings all occur wins over the file without template_contains (for_model; for_config
                  without the template considers only files without template_contains)
  prefix          checkpoint name prefix of the text model ('model.language_model.' for Qwen3.5 / Flash-Next)
  roles           the tensor-name -> role table [{role, match, kind[, layer_types]}], first match wins; `{layer}` in a
                  pattern = '^<prefix>layers\\.(\\d+)\\.', `{prefix}` = '^<prefix>'. A tensor that matches no row: hard
                  error. A row with `layer_types` (a list of layer-type names as transformers' config presents them,
                  keys of architecture.layer_types) applies only to tensors of a decoder layer of one of those types
                  (see "layer types" below)
  linear_roles    decoder-layer linear module name -> role (the per-layer rounding)
  linear_roles_by_type  (optional) layer type -> {module name -> role}: overrides linear_roles in the layers of that
                  type (a module named here needs its layer index: linear_role(name, layer))
                  Roles are the converter's own vocabulary (fitq.convert.roles: what each role means and how the recipe
                  stores it); a settings file only maps the model's names onto them
  rounding        onesided (default --onesided; no converter default: a linear is one-sided only where its settings
                  file says so), shared_expert_inputs (the shared expert linears that share the routed experts' input
                  signs)
  engine_groups   module names that must share one width (the engine's stitched projections)
  budget          bit-plan groups (local name -> group, regex groups), EXL3-style priorities, allowed widths per role
  architecture    converter code path (a key of CODE_PATHS), transformers module and classes, text sub-config, layer
                  types -> attention-mask function, MoE flag, experts / router module names, router classes -> pinned
                  router function (fitq.convert.arch.ROUTER_FUNCTIONS), drafting block, linears without gradient, in-memory
                  model class, embedding / final norm / head names; for the decoder code path and its subclasses the
                  load-time conversion transformers applies: checkpoint_renames (substring -> replacement),
                  experts.layout 'per_expert_checkpoint' (stacking), experts.gate_up_rows 'interleaved' (a fused
                  gate_up stored gate / up / gate / up row by row, Inkling-2; default 'stacked') and checkpoint_concat
                  (optional: parameter name -> [checkpoint names], relative to the layer after the renames,
                  concatenated along dim 0 in that order: fitq.convert.arch.DecoderArch.read_layer); checkpoint_local
                  (optional: decoder-layer module name -> its checkpoint name under the layer prefix, for families
                  whose loader renames the packed linears: records keep the checkpoint's names; default: the module
                  name)
  config_keys     config.json attribute names per quantity (num_experts, experts_per_token, expert_width ...)
  chat_template   turn / thinking markers, tool-call syntax, thinking and reasoning-effort switches (the sentences an
                  effort adds are READ FROM THE MODEL'S OWN TEMPLATE by rendering it, sampletext/corpus/guards.py)
  sampling        the model card's recommended sampling: the ONE home of sampling (thinking / plain, template_kwargs,
                  think_max_new / think_max_len, source, optional card_differs); read and checked by the text tools
                  (sampletext/sampling.py: refused when incomplete or when it differs from generation_config.json)
  memory          conversation-memory bytes per token (an expression over the config), host-side parts, card count
                  and card budget (fitq.budget.card)

  recipe          (optional) the model's own convert defaults, option dest -> value (e.g. rounding, protect,
                  expert_stats, head, mtp, moe_dense): kept switch by switch only where a first-layers comparison on
                  THAT model showed it helps; an option on the command line wins; recorded as recipe.model_recipe
  protect         (optional) the --protect rule's constants fit on this family: share_min (usage share from which a
                  tensor counts as every-token), floor_bits (the floor's width: the file's default code at those bits),
                  source. Without it, --protect auto cleanly defaults to off (no-op) while explicit --protect on refuses
  gaps            (optional, drafts) what the converter does not handle yet for this model: [{part, needs, kind,
                  source}]; information for people, read by nothing (a draft's code path / router names fail loudly)
  generation      (optional) {name, models, source}: the release these models belong to; sibling answers (one
                  model's own answers in another model's text) only within one generation name (sampletext/arms.py)

Layer types (only for a file with `layer_types` rows or linear_roles_by_type; every other file ignores them): a settings
file is bound to its model's config (for_model / for_config) and the layer type of decoder layer l is the text config's
architecture.layer_types_key list (default 'layer_types'; config.json's legacy names renamed as transformers does,
LEGACY_LAYER_TYPES; missing list: architecture.default_layer_type for every layer) at l. A layer at index >= that list's
length (the drafting layer) has architecture.drafting.layer_type, or no type: then only rows without layer_types and
the plain linear_roles apply to it. A typed row or override reached without a bound config is an error, not a guess.

Record names in the FITQ file (format amendment 0.1.1) come from here: record_names() = the layer prefix
'<prefix>layers.', the experts module, the embedding and head names (fitq.format.container.Names; meta.names when they differ
from the 0.1 names).

The settings file decides names and choices only: no number in a FITQ file depends on anything but the model, the text
and the recipe (the three Qwen files reproduce the converter before them bit for bit: converter/NEW_MODEL.md, proofs).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
from pathlib import Path

from fitq.convert.roles import PACKED_ROLES, ROLES, UnknownRole

FORMAT = "fitq-model/1"
DIR = Path(__file__).resolve().parents[1] / "format" / "models"
# architecture.code_path -> (module, class) of the model source (fitq.convert.arch.load_arch).
# Built-in families in fitq/convert/families/*.py using @register_family("...") are also discovered
# automatically via lightweight AST scan (zero torch import for CPU-only `fitq plan`).
CODE_PATHS: dict[str, tuple[str, str]] = {
    "qwen35": ("fitq.convert.arch", "Qwen35Arch"),
    "decoder": ("fitq.convert.arch", "DecoderArch"),
    "qwen4x": ("fitq.convert.families.qwen4x", "Qwen4ExpArch"),
    "glimmer": ("fitq.convert.families.glimmer", "MuseGlimmerArch"),
    "glm5n": ("fitq.convert.families.glm5n", "Glm5NextArch"),
    "inkling2_loop": ("fitq.convert.families.inkling2", "Inkling2LoopArch"),
    "inkling2_small": ("fitq.convert.families.inkling2", "Inkling2SmallArch"),
}
_FAMILIES_SCANNED = False


def register_code_path(code_path: str, module: str, cls_name: str) -> None:
    """Register a model-family adapter class for ``architecture.code_path``."""
    CODE_PATHS[str(code_path)] = (str(module), str(cls_name))


def discover_family_code_paths(force: bool = False) -> dict[str, tuple[str, str]]:
    """Discover ``@register_family("...")`` adapters under ``fitq/convert/families/*.py`` without importing torch."""
    global _FAMILIES_SCANNED
    if _FAMILIES_SCANNED and not force:
        return CODE_PATHS
    fam_dir = Path(__file__).resolve().parent / "families"
    if fam_dir.is_dir():
        for py_path in sorted(fam_dir.glob("*.py")):
            if py_path.name.startswith("_"):
                continue
            try:
                tree = ast.parse(py_path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError):
                continue
            mod = f"fitq.convert.families.{py_path.stem}"
            for node in tree.body:
                if not isinstance(node, ast.ClassDef):
                    continue
                for dec in node.decorator_list:
                    if not isinstance(dec, ast.Call):
                        continue
                    fn = dec.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname == "register_family" and dec.args:
                        arg0 = dec.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and arg0.value:
                            CODE_PATHS[arg0.value] = (mod, node.name)
    _FAMILIES_SCANNED = True
    return CODE_PATHS
KINDS = ("packed", "exact", "int8row", "plain8")
# config.json layer-type names -> the names transformers' config presents (read: transformers 5.22.2
# configuration_utils._LEGACY_LAYER_TYPE_REMAP); the settings' layer-type names are transformers' ones
LEGACY_LAYER_TYPES = {"mamba": "linear_attention", "attention": "full_attention",
                      "deepseek_sparse_attention": "indexed_attention", "qwen_sparse_attention": "indexed_attention"}
_UNBOUND = object()
REQUIRED = ("format", "name", "match", "prefix", "roles", "linear_roles", "rounding", "engine_groups",
            "budget", "architecture", "config_keys", "chat_template", "sampling", "memory")


class SettingsError(ValueError):
    pass


def _compile(pattern: str, prefix: str) -> re.Pattern:
    p = re.escape(prefix)
    return re.compile(pattern.replace("{layer}", "^" + p + r"layers\.(\d+)\.").replace("{prefix}", "^" + p))


class ModelSettings:
    """One settings file, checked and compiled."""

    def __init__(self, doc: dict, path: Path | None = None, raw: bytes | None = None):
        missing = [k for k in REQUIRED if k not in doc]
        if missing:
            raise SettingsError(f"{path}: settings file without {missing}")
        if doc["format"] != FORMAT:
            raise SettingsError(f"{path}: format {doc['format']!r}, expected {FORMAT!r}")
        self.doc, self.path = doc, path
        self.verified = bool(doc.get("verified", False))
        self.sha256 = hashlib.sha256(raw if raw is not None else json.dumps(doc, sort_keys=True).encode()).hexdigest()
        self.name = doc["name"]
        self.template_contains = tuple(doc["match"].get("template_contains") or ())
        if not all(isinstance(s, str) and s for s in self.template_contains):
            raise SettingsError(f"{path}: match.template_contains must be a list of non-empty strings")
        self.protect = doc.get("protect")
        if self.protect is not None:
            p = self.protect
            if (not isinstance(p, dict) or not isinstance(p.get("share_min"), (int, float))
                    or not 0 < p["share_min"] <= 1 or isinstance(p.get("floor_bits"), bool)
                    or not isinstance(p.get("floor_bits"), int) or not isinstance(p.get("source"), str)):
                raise SettingsError(f"{path}: protect must be {{share_min (0 < x <= 1), floor_bits (int), source}}, "
                                    f"got {p!r}")
        self.model_types = tuple(doc["match"]["model_type"])
        self.prefix = doc["prefix"]
        self.layer_re = re.compile("^" + re.escape(self.prefix) + r"layers\.(\d+)\.")
        self.arch = doc["architecture"]
        known_types = set(self.arch.get("layer_types") or {})

        def types_of(where, ts):
            if not isinstance(ts, list) or not ts or not all(isinstance(t, str) for t in ts):
                raise SettingsError(f"{path}: {where}: layer_types must be a non-empty list of layer-type names")
            bad_t = sorted(set(ts) - known_types)
            if bad_t:
                raise SettingsError(f"{path}: {where}: layer types {bad_t} are not in architecture.layer_types "
                                    f"{sorted(known_types)}")
            return frozenset(ts)

        self.table = []
        for r in doc["roles"]:
            if r["role"] not in ROLES:
                raise SettingsError(f"{path}: role row {r}: role {r['role']!r} is not in fitq.convert.roles.ROLES")
            if r["kind"] not in KINDS:
                raise SettingsError(f"{path}: role row {r}: kind {r['kind']!r} not one of {KINDS}")
            ts = types_of(f"role row {r}", r["layer_types"]) if "layer_types" in r else None
            self.table.append((r["role"], _compile(r["match"], self.prefix), r["kind"], ts))
        self.linear_roles = dict(doc["linear_roles"])
        self.linear_roles_by_type = {t: dict(m) for t, m in (doc.get("linear_roles_by_type") or {}).items()}
        if self.linear_roles_by_type:
            types_of("linear_roles_by_type", list(self.linear_roles_by_type))
        bad = sorted(set(self.linear_roles.values()).union(*map(dict.values, self.linear_roles_by_type.values()))
                     - ROLES)
        if bad:
            raise SettingsError(f"{path}: linear_roles uses roles {bad} that are not in fitq.convert.roles.ROLES")
        # by type: the file has role rows or linear roles that depend on the layer type (bind() to a config)
        self.by_type = bool(self.linear_roles_by_type) or any(ts is not None for *_, ts in self.table)
        self._typed_linears = frozenset().union(*self.linear_roles_by_type.values())
        self.layer_types = _UNBOUND    # bound copies: tuple of the decoder layers' types (or None: config without)
        rd = doc["rounding"]
        self.onesided = tuple(rd["onesided"])
        self.shared_expert_inputs = tuple(rd["shared_expert_inputs"])
        self.engine_groups = tuple(tuple(g) for g in doc["engine_groups"])
        self.budget = doc["budget"]
        discover_family_code_paths()
        if self.arch["code_path"] not in CODE_PATHS:
            raise SettingsError(f"{path}: architecture.code_path {self.arch['code_path']!r}: the converter has the code "
                                f"paths {sorted(CODE_PATHS)} (see CONTRIBUTING.md to add a new family plugin)")
        self.config_keys = doc["config_keys"]
        self.chat = doc["chat_template"]
        self.sampling = doc["sampling"]
        self.memory = doc["memory"]
        # optional: the model's own recipe defaults (convert option dest -> value), kept switch by switch only where a
        # first-layers comparison on THAT model showed it helps (converter/NEW_MODEL.md); Qwen files: none (DEFAULTS)
        self.recipe = dict(doc.get("recipe") or {})

    # -- names ----------------------------------------------------------------------------------------------------------
    def classify(self, name: str) -> tuple[str, str]:
        """(role, storage kind) of a checkpoint tensor; unknown -> UnknownRole. A row with layer_types applies only to
        a tensor of a decoder layer of one of those types (bound settings: bind())."""
        for role, rx, kind, ts in self.table:
            if rx.search(name) and (ts is None or self.layer_type(self.layer_of(name), name) in ts):
                return role, kind
        raise UnknownRole(f"tensor {name!r} has no role in the model settings {self.name} "
                          f"({self.path}: roles; no default role: add it explicitly)")

    def linear_role(self, name: str, layer: int | None = None) -> str:
        """Role of a decoder-layer nn.Linear by its module name (in decoder layer `layer`: needed for a module whose
        role depends on the layer type, linear_roles_by_type); unknown -> UnknownRole."""
        if name in self._typed_linears:
            if layer is None:
                raise SettingsError(f"linear {name!r}: its role depends on the layer type in the model settings "
                                    f"{self.name} ({self.path}: linear_roles_by_type); the caller must give its layer")
            role = self.linear_roles_by_type.get(self.layer_type(layer, name), {}).get(name)
            if role is not None:
                return role
        if name not in self.linear_roles:
            raise UnknownRole(f"linear {name!r} of a decoder layer has no role in the model settings {self.name} "
                              f"({self.path}: linear_roles)")
        return self.linear_roles[name]

    def layer_type(self, l: int | None, what: str = "") -> str | None:
        """the type of decoder layer l in the bound config (None: no layer index; the drafting layer, i.e. l past the
        config's list or l < 0 = round_dense's drafting block: architecture.drafting.layer_type or None); unbound
        settings: error"""
        if l is None:
            return None
        if self.layer_types is _UNBOUND:
            raise SettingsError(f"{what or f'layer {l}'}: the model settings {self.name} ({self.path}) have roles by "
                                f"layer type and are not bound to a model config (settings.for_model / for_config / "
                                f"bind)")
        if self.layer_types is None:
            raise SettingsError(f"{what or f'layer {l}'}: the model settings {self.name} have roles by layer type and "
                                f"the model config has no layer types (architecture.layer_types_key) and no "
                                f"architecture.default_layer_type")
        if 0 <= l < len(self.layer_types):
            return self.layer_types[l]
        return (self.drafting or {}).get("layer_type")

    def bind(self, cfg: dict) -> "ModelSettings":
        """these settings for one model config (config.json dict): a copy that knows the decoder layers' types; a
        file without roles by layer type is returned as it is"""
        if not self.by_type:
            return self
        tc = self.text_config(cfg)
        lt = tc.get(self.arch.get("layer_types_key", "layer_types"))
        if lt is None and self.arch.get("default_layer_type") is not None and self.value(tc, "layers") is not None:
            lt = [self.arch["default_layer_type"]] * int(self.value(tc, "layers"))
        b = copy.copy(self)
        b.layer_types = None if lt is None else tuple(LEGACY_LAYER_TYPES.get(t, t) for t in lt)
        return b

    def layer_prefix(self, l: int) -> str:
        return f"{self.prefix}layers.{l}."

    def layer_of(self, name: str) -> int | None:
        m = self.layer_re.match(name)
        return int(m.group(1)) if m else None

    @property
    def embedding_name(self) -> str:
        return self.prefix + self.arch["embedding"]

    @property
    def final_norm_name(self) -> str:
        return self.prefix + self.arch["final_norm"]

    @property
    def head_name(self) -> str:
        return self.arch["head"]

    @property
    def experts_module(self) -> str:
        """the routed experts' module inside a decoder layer (architecture.experts.module; 'mlp.experts' for a dense
        model's file)"""
        return (self.arch.get("experts") or {}).get("module", "mlp.experts")

    def checkpoint_local(self, name: str) -> str:
        """the checkpoint name (under the layer prefix, without '.weight') of a decoder-layer linear given by its module
        name: architecture.checkpoint_local, else the module name itself"""
        return (self.arch.get("checkpoint_local") or {}).get(name, name)

    def record_names(self) -> dict:
        """the FITQ file's record names (SPEC §4.2.3, amendment 0.1.1; fitq.format.container.Names): decoder-layer prefix,
        experts module, embedding and head record names"""
        return {"layers": self.prefix + "layers.", "experts": self.experts_module, "embedding": self.embedding_name,
                "head": self.head_name}

    @property
    def drafting(self) -> dict | None:
        return self.arch.get("drafting")

    @property
    def moe(self) -> bool:
        return bool(self.arch["moe"])

    @property
    def role_code_roles(self) -> tuple:
        """the trunk roles --role-code can name for this model: the packed roles (fitq.convert.roles.PACKED_ROLES; the
        drafting block's mtp_fc follows --mtp) that its role table or linear roles use"""
        used = {r for r, *_ in self.table} | set(self.linear_roles.values()).union(
            *map(dict.values, self.linear_roles_by_type.values()))
        return tuple(sorted(used & (PACKED_ROLES - {"mtp_fc"})))

    @property
    def code_file(self) -> str:
        """the source file of the model's code path (architecture.code_path -> CODE_PATHS module), e.g. 'arch.py'"""
        discover_family_code_paths()
        return CODE_PATHS[self.arch["code_path"]][0].rsplit(".", 1)[-1] + ".py"

    # -- config ---------------------------------------------------------------------------------------------------------
    def text_config(self, cfg: dict) -> dict:
        """the text model's config dict inside config.json (architecture.text_config: a key, or null = the root)"""
        k = self.arch.get("text_config")
        return cfg[k] if k else cfg

    def value(self, tc, key: str, default=None):
        """config quantity `key` (config_keys: its attribute names in order) of a config object or dict"""
        for n in self.config_keys.get(key, [key]):
            v = tc.get(n) if isinstance(tc, dict) else getattr(tc, n, None)
            if v is not None:
                return v
        return default

    def kv_bytes_per_token(self, tc: dict) -> int:
        """conversation-memory bytes per token: memory.kv_bytes_per_token evaluated over the text config"""
        return int(evaluate(self.memory["kv_bytes_per_token"], tc, self.arch.get("layer_types_key", "layer_types")))

    def host_side(self, name: str) -> bool:
        """True for checkpoint / record names the engine keeps in host memory (memory.host_side)"""
        h = self.memory["host_side"]
        return any(s in name for s in h["contains"]) or name.startswith(tuple(h["prefixes"]))

    def record(self) -> dict:
        return {"name": self.name, "file": self.path.name if self.path else None, "sha256": self.sha256}


# ----------------------------------------------------------------------------------------------------------------------
# expressions (memory figures): + - * / // ( ), numbers, config names, count('layer_type'), get('name', default)
# ----------------------------------------------------------------------------------------------------------------------
_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b}


def evaluate(expr: str, tc: dict, types_key: str = "layer_types"):
    """value of a settings expression over a (text) config dict (count() counts the config's list types_key); a name
    the config lacks is an error"""
    lt = tc.get(types_key) or []

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.Name):
            if n.id not in tc or not isinstance(tc[n.id], (int, float)):
                raise SettingsError(f"expression {expr!r}: config has no number {n.id!r}")
            return tc[n.id]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id == "len" and len(n.args) == 1:
                arg0 = n.args[0]
                if isinstance(arg0, ast.Name):
                    key = arg0.id
                elif isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    key = arg0.value
                else:
                    raise SettingsError(f"expression {expr!r}: len() argument must be a config key")
                v = tc.get(key)
                if not isinstance(v, (list, tuple)):
                    raise SettingsError(f"expression {expr!r}: config has no list {key!r}")
                return len(v)
            args = [a.value for a in n.args if isinstance(a, ast.Constant)]
            if len(args) != len(n.args):
                raise SettingsError(f"expression {expr!r}: function arguments must be constants")
            if n.func.id == "count" and len(args) == 1:
                return sum(1 for t in lt if t == args[0])
            if n.func.id == "get" and len(args) == 2:
                v = tc.get(args[0])
                return args[1] if v is None else v
        raise SettingsError(f"expression {expr!r}: {ast.dump(n)[:80]} is not allowed")

    return ev(ast.parse(expr, mode="eval"))


# ----------------------------------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------------------------------
_FILES: dict = {}     # resolved file path -> ModelSettings
_MODELS: dict = {}    # resolved model dir -> ModelSettings


def load(path) -> ModelSettings:
    p = Path(path).resolve()
    if p not in _FILES:
        raw = p.read_bytes()
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as e:
            raise SettingsError(f"{p}: not JSON ({e})") from None
        _FILES[p] = ModelSettings(doc, p, raw)
    return _FILES[p]


def available() -> list[ModelSettings]:
    return [load(p) for p in sorted(DIR.glob("*.json"))]


def _template_text(s: ModelSettings, model_dir) -> str | None:
    """chat template text of model_dir: standalone file (chat_template.file), or tokenizer_config.json's chat_template"""
    d = Path(model_dir)
    name = s.chat.get("file")
    if name and name != "tokenizer_config.json":
        f = d / name
        return f.read_text() if f.is_file() else None
    tc = d / "tokenizer_config.json"
    if not tc.is_file():
        return None
    try:
        tmpl = json.loads(tc.read_text()).get("chat_template")
    except ValueError:
        return None
    return tmpl if isinstance(tmpl, str) else None


def _template_holds(s: ModelSettings, model_dir) -> bool:
    """s has match.template_contains and the model directory's chat template holds every one of its strings"""
    if not s.template_contains or model_dir is None:
        return False
    text = _template_text(s, model_dir)
    return text is not None and all(x in text for x in s.template_contains)


GENERIC_HF_DENSE_SPECS: dict[str, dict] = {
    "llama": {
        "module": "transformers.models.llama.modeling_llama",
        "classes": {"layer": "LlamaDecoderLayer", "norm": "LlamaRMSNorm", "rotary": "LlamaRotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "extra_roles": [],
    },
    "mistral": {
        "module": "transformers.models.mistral.modeling_mistral",
        "classes": {"layer": "MistralDecoderLayer", "norm": "MistralRMSNorm", "rotary": "MistralRotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "extra_roles": [],
    },
    "qwen2": {
        "module": "transformers.models.qwen2.modeling_qwen2",
        "classes": {"layer": "Qwen2DecoderLayer", "norm": "Qwen2RMSNorm", "rotary": "Qwen2RotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "extra_roles": [{"role": "exact_misc", "match": r"{layer}self_attn\.(q|k|v|o)_proj\.bias$", "kind": "exact"}],
    },
    "qwen3": {
        "module": "transformers.models.qwen3.modeling_qwen3",
        "classes": {"layer": "Qwen3DecoderLayer", "norm": "Qwen3RMSNorm", "rotary": "Qwen3RotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "extra_roles": [{"role": "norms", "match": r"{layer}self_attn\.(q|k)_norm\.weight$", "kind": "exact"}],
    },
    "gemma": {
        "module": "transformers.models.gemma.modeling_gemma",
        "classes": {"layer": "GemmaDecoderLayer", "norm": "GemmaRMSNorm", "rotary": "GemmaRotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "extra_roles": [],
    },
    "gemma2": {
        "module": "transformers.models.gemma2.modeling_gemma2",
        "classes": {"layer": "Gemma2DecoderLayer", "norm": "Gemma2RMSNorm", "rotary": "Gemma2RotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "extra_roles": [
            {"role": "norms", "match": r"{layer}(pre_feedforward_layernorm|post_feedforward_layernorm)\.weight$", "kind": "exact"},
        ],
    },
    "gemma3": {
        "module": "transformers.models.gemma3.modeling_gemma3",
        "classes": {"layer": "Gemma3DecoderLayer", "norm": "Gemma3RMSNorm", "rotary": "Gemma3RotaryEmbedding", "inmemory_model": None},
        "layer_types": {
            "full_attention": "create_causal_mask",
            "sliding_attention": "create_sliding_window_causal_mask",
        },
        "extra_roles": [
            {"role": "norms", "match": r"{layer}(pre_feedforward_layernorm|post_feedforward_layernorm|self_attn\.(q|k)_norm)\.weight$", "kind": "exact"},
        ],
    },
    "gemma3_text": {
        "module": "transformers.models.gemma3.modeling_gemma3",
        "classes": {"layer": "Gemma3DecoderLayer", "norm": "Gemma3RMSNorm", "rotary": "Gemma3RotaryEmbedding", "inmemory_model": None},
        "layer_types": {
            "full_attention": "create_causal_mask",
            "sliding_attention": "create_sliding_window_causal_mask",
        },
        "extra_roles": [
            {"role": "norms", "match": r"{layer}(pre_feedforward_layernorm|post_feedforward_layernorm|self_attn\.(q|k)_norm)\.weight$", "kind": "exact"},
        ],
    },
    "phi3": {
        "module": "transformers.models.phi3.modeling_phi3",
        "classes": {"layer": "Phi3DecoderLayer", "norm": "Phi3RMSNorm", "rotary": "Phi3RotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "extra_roles": [
            {"role": "attn", "match": r"{layer}self_attn\.(qkv|o)_proj\.weight$", "kind": "packed"},
            {"role": "mlp", "match": r"{layer}mlp\.gate_up_proj\.weight$", "kind": "packed"},
        ],
        "linear_roles": {
            "self_attn.qkv_proj": "attn",
            "self_attn.o_proj": "attn",
            "mlp.gate_up_proj": "mlp",
            "mlp.down_proj": "mlp",
        },
        "onesided": [],
        "engine_groups": [],
        "budget_groups": {
            "self_attn.qkv_proj": "attn_in",
            "self_attn.o_proj": "attn_out",
            "mlp.gate_up_proj": "mlp_in",
            "mlp.down_proj": "mlp_out",
        },
    },
}


GENERIC_HF_MOE_SPECS: dict[str, dict] = {
    "mixtral": {
        "module": "transformers.models.mixtral.modeling_mixtral",
        "classes": {"layer": "MixtralDecoderLayer", "norm": "MixtralRMSNorm", "rotary": "MixtralRotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "experts_module": "block_sparse_moe.experts",
        "router_module": "block_sparse_moe.gate",
        "routers": {"MixtralTopKRouter": "softmax_topk_renorm_f32"},
        "expert_layout": "per_expert_checkpoint",
        "expert_proj_rx": r"(w1|w2|w3)",
    },
    "qwen2_moe": {
        "module": "transformers.models.qwen2_moe.modeling_qwen2_moe",
        "classes": {"layer": "Qwen2MoeDecoderLayer", "norm": "Qwen2MoeRMSNorm", "rotary": "Qwen2MoeRotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "experts_module": "mlp.experts",
        "router_module": "mlp.gate",
        "routers": {"Qwen2MoeTopKRouter": "softmax_topk"},
        "expert_layout": "per_expert_checkpoint",
        "expert_proj_rx": r"(gate|up|down)_proj",
    },
    "qwen3_moe": {
        "module": "transformers.models.qwen3_moe.modeling_qwen3_moe",
        "classes": {"layer": "Qwen3MoeDecoderLayer", "norm": "Qwen3MoeRMSNorm", "rotary": "Qwen3MoeRotaryEmbedding", "inmemory_model": None},
        "layer_types": {"full_attention": "create_causal_mask"},
        "experts_module": "mlp.experts",
        "router_module": "mlp.gate",
        "routers": {"Qwen3MoeTopKRouter": "softmax_topk"},
        "expert_layout": "per_expert_checkpoint",
        "expert_proj_rx": r"(gate|up|down)_proj",
    },
}


_HF_MODULE_ALIASES: dict[str, str] = {
    "gemma3_text": "gemma3",
}


def _discover_hf_classes(model_type: str, cfg: dict) -> tuple[str, dict, dict]:
    """Dynamically introspect ``transformers`` modeling module for standard HF DecoderLayer/RMSNorm/Rotary/Router
    classes, or infer canonical non-None class names from ``architectures`` for header-only planning."""
    import importlib
    mod_mt = _HF_MODULE_ALIASES.get(model_type, model_type)
    mod_name = f"transformers.models.{mod_mt}.modeling_{mod_mt}"
    discovered_classes: dict[str, str | None] = {}
    discovered_routers: dict[str, str] = {}
    try:
        mod = importlib.import_module(mod_name)
        names = [k for k in dir(mod) if isinstance(getattr(mod, k, None), type)]
        layer_cands = [k for k in names if k.endswith("DecoderLayer")]
        norm_cands = [k for k in names if k.endswith("RMSNorm")] or [k for k in names if k.endswith("LayerNorm")]
        rot_cands = [k for k in names if k.endswith("RotaryEmbedding")]
        router_cands = [k for k in names if k.endswith("TopKRouter") or k.endswith("TopkRouter")]
        if layer_cands and norm_cands and rot_cands:
            discovered_classes = {
                "layer": sorted(layer_cands, key=len)[0],
                "norm": sorted(norm_cands, key=len)[0],
                "rotary": sorted(rot_cands, key=len)[0],
                "inmemory_model": None,
            }
        tc_r = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        default_router_fn = (
            "sigmoid_bias_group_topk_scaled"
            if (tc_r.get("scoring_func") == "sigmoid" and tc_r.get("n_group"))
            else "softmax_topk"
        )
        for rc in router_cands:
            discovered_routers[rc] = default_router_fn
    except Exception:
        pass

    if not discovered_routers and model_type == "deepseek_v3":
        tc_r = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        if tc_r.get("scoring_func") == "sigmoid" and tc_r.get("n_group"):
            discovered_routers["DeepseekV3TopkRouter"] = "sigmoid_bias_group_topk_scaled"

    if discovered_classes:
        return mod_name, discovered_classes, discovered_routers

    # Header-only fallback: infer canonical CamelCase stem from architectures (e.g. MyNewLlmForCausalLM -> MyNewLlm)
    stem = None
    for arch in (cfg.get("architectures") or []):
        if isinstance(arch, str):
            for suf in ("ForCausalLM", "ForConditionalGeneration", "Model"):
                if arch.endswith(suf) and len(arch) > len(suf):
                    stem = arch[:-len(suf)]
                    break
        if stem:
            break
    if not stem:
        parts = [p for p in re.split(r"[^A-Za-z0-9]+", str(model_type)) if p]
        stem = "".join(p[:1].upper() + p[1:] for p in parts) if parts else None
    if not stem:
        raise SettingsError(
            f"model_type {model_type!r}: cannot determine transformers layer/norm/rotary classes; "
            f"pass --model-settings FILE"
        )
    return mod_name, {
        "layer": f"{stem}DecoderLayer",
        "norm": f"{stem}RMSNorm",
        "rotary": f"{stem}RotaryEmbedding",
        "inmemory_model": None,
    }, discovered_routers


def _peek_safetensors_shapes(model_dir) -> dict[str, list[int]]:
    """Read tensor shapes ONLY from safetensors headers in ``model_dir`` (zero weight bytes loaded)."""
    if model_dir is None:
        return {}
    import struct
    d = Path(model_dir)
    shapes: dict[str, list[int]] = {}
    for fp in sorted(d.glob("*.safetensors")):
        try:
            with open(fp, "rb") as f:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    continue
                hdr_len = struct.unpack("<Q", raw_len)[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            for k, v in hdr.items():
                if k != "__metadata__" and isinstance(v, dict) and isinstance(v.get("shape"), list):
                    shapes[k] = list(v["shape"])
        except (OSError, ValueError):
            continue
    if not shapes:
        hdr_file = d / ".fitq_safetensors_headers.json"
        if hdr_file.is_file():
            try:
                tmap = json.loads(hdr_file.read_text(encoding="utf-8")).get("tensors")
                if isinstance(tmap, dict):
                    for k, v in tmap.items():
                        if isinstance(v, dict) and isinstance(v.get("shape"), list):
                            shapes[str(k)] = [int(x) for x in v["shape"]]
            except (OSError, ValueError):
                pass
    return shapes


def _peek_safetensors_names(model_dir) -> list[str]:
    """Read tensor names ONLY from safetensors headers in ``model_dir`` (zero weight bytes loaded)."""
    if model_dir is None:
        return []
    import struct
    d = Path(model_dir)
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        try:
            wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map")
            if isinstance(wmap, dict) and wmap:
                return sorted(wmap.keys())
        except (OSError, json.JSONDecodeError):
            pass
    names: list[str] = []
    for fp in sorted(d.glob("*.safetensors")):
        try:
            with open(fp, "rb") as f:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    continue
                hdr_len = struct.unpack("<Q", raw_len)[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            names.extend(k for k in hdr if k != "__metadata__")
        except (OSError, ValueError):
            continue
    if not names:
        hdr_file = d / ".fitq_safetensors_headers.json"
        if hdr_file.is_file():
            try:
                tmap = json.loads(hdr_file.read_text(encoding="utf-8")).get("tensors")
                if isinstance(tmap, dict) and tmap:
                    return sorted(str(k) for k in tmap.keys())
            except (OSError, ValueError):
                pass
    return sorted(set(names))


def _is_standard_hf_transformer(cfg: dict, tensor_names: list[str]) -> bool:
    """True when config.json (and optional safetensors headers) describes a standard HF CausalLM/MoE transformer."""
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    has_dims = (
        isinstance(tc.get("num_hidden_layers"), int) and tc["num_hidden_layers"] > 0
        and isinstance(tc.get("hidden_size"), int) and tc["hidden_size"] > 0
        and isinstance(tc.get("num_attention_heads"), int) and tc["num_attention_heads"] > 0
    )
    if not has_dims:
        return False
    archs = cfg.get("architectures") or []
    is_causal_arch = any(
        isinstance(a, str) and (a.endswith("ForCausalLM") or a.endswith("ForConditionalGeneration"))
        for a in archs
    )
    has_std_tensors = any(
        any(
            s in n
            for s in (
                ".self_attn.q_proj.",
                ".self_attn.qkv_proj.",
                ".self_attn.q_a_proj.",
                ".self_attn.kv_a_proj_with_mqa.",
            )
        )
        for n in tensor_names
    ) and any(
        any(s in n for s in (".mlp.", ".block_sparse_moe.")) for n in tensor_names
    )
    is_moe_cfg = any(
        isinstance(tc.get(k), int) and tc[k] > 1
        for k in ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts")
    )
    return is_causal_arch or has_std_tensors or is_moe_cfg


def generic_hf_settings(model_type: str, cfg: dict | None = None, model_dir=None) -> ModelSettings:
    """Build an auto-detected ModelSettings for standard HuggingFace CausalLM / MoE architectures (D3)."""
    cfg = cfg or {}
    tc_key = "text_config" if isinstance(cfg.get("text_config"), dict) else None
    tc = cfg[tc_key] if tc_key else cfg
    tensor_names = _peek_safetensors_names(model_dir)

    dense_spec = GENERIC_HF_DENSE_SPECS.get(model_type)
    moe_spec = GENERIC_HF_MOE_SPECS.get(model_type)

    if dense_spec is None and moe_spec is None and not _is_standard_hf_transformer(cfg, tensor_names):
        supported = ", ".join(sorted(set(GENERIC_HF_DENSE_SPECS) | set(GENERIC_HF_MOE_SPECS)))
        raise SettingsError(
            f"model_type {model_type!r}: no settings file in {DIR} and not a recognized standard HuggingFace "
            f"CausalLM/MoE config (known fallbacks: {supported}; add a settings JSON or pass --model-settings FILE)"
        )

    # Detect prefix & tensor layout from safetensors headers when available
    prefix = "model."
    if any(n.startswith("model.language_model.layers.") for n in tensor_names):
        prefix = "model.language_model."
    elif any(n.startswith("language_model.model.layers.") for n in tensor_names):
        prefix = "language_model.model."
    elif any(n.startswith("transformer.layers.") for n in tensor_names):
        prefix = "transformer."
    head_tensor = (
        "language_model.lm_head.weight"
        if any(n == "language_model.lm_head.weight" for n in tensor_names)
        else "lm_head.weight"
    )

    is_moe = (
        moe_spec is not None
        or any(isinstance(tc.get(k), int) and tc[k] > 1 for k in ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"))
        or any(".experts." in n for n in tensor_names)
    )

    has_head_dim = isinstance(tc.get("head_dim"), (int, float))
    has_kv_heads = isinstance(tc.get("num_key_value_heads"), (int, float))
    kv_heads_term = "num_key_value_heads" if has_kv_heads else "num_attention_heads"
    if tc.get("kv_lora_rank"):
        kv_expr = "num_hidden_layers * (kv_lora_rank + get('qk_rope_head_dim', 0)) * 2"
        kv_replicated = True
    else:
        hd_term = "head_dim" if has_head_dim else "(hidden_size // num_attention_heads)"
        kv_expr = f"num_hidden_layers * 2 * {kv_heads_term} * {hd_term} * 2"
        kv_replicated = False

    has_qkv_fused = any(".self_attn.qkv_proj." in n for n in tensor_names) or (model_type == "phi3")
    has_gate_up_fused = any(".mlp.gate_up_proj." in n for n in tensor_names) or (model_type == "phi3")
    has_mla = bool(tc.get("kv_lora_rank")) or any(
        ".self_attn.q_a_proj." in n or ".self_attn.kv_a_proj_with_mqa." in n for n in tensor_names
    )
    has_block_sparse = any(".block_sparse_moe." in n for n in tensor_names) or (moe_spec is not None and moe_spec["experts_module"].startswith("block_sparse_moe"))
    experts_mod = (moe_spec["experts_module"] if moe_spec else ("block_sparse_moe.experts" if has_block_sparse else "mlp.experts"))
    router_mod = (moe_spec["router_module"] if moe_spec else ("block_sparse_moe.gate" if has_block_sparse else "mlp.gate"))
    exp_esc = re.escape(experts_mod)
    rtr_esc = re.escape(router_mod)

    fused_exp_re = re.compile(rf"\.{exp_esc}\.(gate_up_proj|down_proj|w13_weight|w2_weight)$")
    fused_cands = [n for n in tensor_names if fused_exp_re.search(n)]
    has_fused_experts = False
    if fused_cands:
        shapes = _peek_safetensors_shapes(model_dir)
        if shapes:
            has_fused_experts = any(len(shapes.get(c, ())) == 3 for c in fused_cands)
        else:
            has_fused_experts = True

    roles: list[dict] = []
    if has_qkv_fused:
        roles.append({"role": "attn", "match": r"{layer}self_attn\.(qkv|o)_proj\.weight$", "kind": "packed"})
    else:
        roles.append({
            "role": "attn",
            "match": r"{layer}self_attn\.(q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj)\.weight$",
            "kind": "packed",
        })
    if has_gate_up_fused:
        roles.append({"role": "mlp", "match": r"{layer}mlp\.(gate_up|down)_proj\.weight$", "kind": "packed"})
    else:
        roles.append({"role": "mlp", "match": r"{layer}mlp\.(gate|up|down)_proj\.weight$", "kind": "packed"})

    if is_moe:
        roles.extend([
            {"role": "experts", "match": rf"{{layer}}{exp_esc}\.\d+\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$", "kind": "packed"},
            {"role": "experts", "match": rf"{{layer}}{exp_esc}\.(gate_up_proj|down_proj|w13_weight|w2_weight)$", "kind": "packed"},
            {"role": "shared", "match": r"{layer}mlp\.shared_expert[s]?\.(gate|up|down)_proj\.weight$", "kind": "packed"},
            {"role": "router", "match": rf"{{layer}}({rtr_esc}|mlp\.shared_expert_gate)\.(weight|bias|e_score_correction_bias)$", "kind": "exact"},
        ])

    if dense_spec is not None:
        roles.extend(dense_spec.get("extra_roles", ()))
    # Common optional HF mtp/norms/biases/vision (MTP before norms so DeepSeek-V3 enorm/hnorm/shared_head match mtp)
    roles.extend([
        {"role": "mtp", "match": r"^(language_model\.)?mtp\.|{layer}(eh_proj|enorm|hnorm|shared_head)\.", "kind": "exact"},
        {
            "role": "norms",
            "match": (
                r"{layer}(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|"
                r"post_feedforward_layernorm|self_attn\.(q|k)_norm|self_attn\.(q_a|kv_a)_layernorm|"
                r".*(norm|layernorm))\.weight$"
            ),
            "kind": "exact",
        },
        {"role": "exact_misc", "match": r"{layer}.*\.bias$", "kind": "exact"},
        {"role": "norms", "match": r"{prefix}.*(norm|layernorm)\.weight$", "kind": "exact"},
        {"role": "exact_misc", "match": r"{prefix}.*\.bias$", "kind": "exact"},
        {"role": "embedding", "match": r"{prefix}embed_tokens\.weight$", "kind": "int8row"},
        {"role": "head", "match": r"^(language_model\.)?lm_head\.weight$", "kind": "plain8"},
        {"role": "exact_misc", "match": r"^(language_model\.)?lm_head\.bias$", "kind": "exact"},
        {"role": "vision", "match": r"^(model\.)?(visual|vision_tower|multi_modal_projector)\.", "kind": "exact"},
    ])

    if dense_spec and dense_spec.get("linear_roles"):
        linear_roles = dict(dense_spec["linear_roles"])
    else:
        linear_roles = {}
        if has_qkv_fused:
            linear_roles.update({"self_attn.qkv_proj": "attn", "self_attn.o_proj": "attn"})
        else:
            linear_roles.update({
                "self_attn.q_proj": "attn", "self_attn.k_proj": "attn",
                "self_attn.v_proj": "attn", "self_attn.o_proj": "attn",
            })
        if has_mla:
            linear_roles.update({
                "self_attn.q_a_proj": "attn",
                "self_attn.q_b_proj": "attn",
                "self_attn.kv_a_proj_with_mqa": "attn",
                "self_attn.kv_b_proj": "attn",
            })
        if has_gate_up_fused:
            linear_roles.update({"mlp.gate_up_proj": "mlp", "mlp.down_proj": "mlp"})
        else:
            linear_roles.update({
                "mlp.gate_proj": "mlp", "mlp.up_proj": "mlp", "mlp.down_proj": "mlp",
            })
    if is_moe:
        linear_roles.update({
            "mlp.shared_expert.gate_proj": "shared",
            "mlp.shared_expert.up_proj": "shared",
            "mlp.shared_expert.down_proj": "shared",
            "mlp.shared_experts.gate_proj": "shared",
            "mlp.shared_experts.up_proj": "shared",
            "mlp.shared_experts.down_proj": "shared",
        })

    if dense_spec is not None and dense_spec.get("engine_groups") is not None:
        engine_groups = dense_spec["engine_groups"]
    else:
        engine_groups = []
        if not has_qkv_fused and not has_mla:
            engine_groups.append(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])
        if not has_gate_up_fused:
            engine_groups.append(["mlp.gate_proj", "mlp.up_proj"])
        if is_moe:
            if any(".mlp.shared_experts." in n for n in tensor_names):
                engine_groups.append(["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"])
            else:
                engine_groups.append(["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"])

    budget_groups = (
        dict(dense_spec["budget_groups"])
        if (dense_spec and dense_spec.get("budget_groups"))
        else {
            "self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in",
            "self_attn.q_a_proj": "attn_in", "self_attn.q_b_proj": "attn_in",
            "self_attn.kv_a_proj_with_mqa": "attn_in", "self_attn.kv_b_proj": "attn_in",
            "self_attn.qkv_proj": "attn_in", "self_attn.o_proj": "attn_out",
            "mlp.gate_proj": "mlp_in", "mlp.up_proj": "mlp_in", "mlp.gate_up_proj": "mlp_in", "mlp.down_proj": "mlp_out",
        }
    )

    spec_src = dense_spec or moe_spec or {}
    if spec_src.get("classes"):
        tf_mod = spec_src["module"]
        tf_classes = dict(spec_src["classes"])
        tf_routers = dict(spec_src.get("routers") or {})
    else:
        tf_mod, tf_classes, tf_routers = _discover_hf_classes(model_type, cfg)
    layer_types = dict(spec_src.get("layer_types") or {"full_attention": "create_causal_mask"})
    if (
        ((tc.get("sliding_window") or tc.get("sliding_window_size")) and tc.get("use_sliding_window") is not False)
        or ("sliding_attention" in (tc.get("layer_types") or ()))
        or (model_type in ("gemma2", "gemma3", "gemma3_text") and "sliding_window" not in tc)
    ):
        layer_types.setdefault("sliding_attention", "create_sliding_window_causal_mask")

    expert_layout = (
        "fused_checkpoint"
        if has_fused_experts
        else (moe_spec["expert_layout"] if moe_spec else ("per_expert_checkpoint" if is_moe else None))
    )
    has_w13_w2 = has_fused_experts and any(
        c.endswith(".w13_weight") or c.endswith(".w2_weight") for c in fused_cands
    )
    experts_cfg: dict = {
        "module": experts_mod,
        "router": router_mod,
        "layout": expert_layout,
    }
    if has_w13_w2:
        experts_cfg["fused"] = {"gate_up": "w13_weight", "down": "w2_weight"}
    arch_extra: dict = {}
    if has_w13_w2:
        arch_extra["checkpoint_renames"] = {".w13_weight": ".gate_up_proj", ".w2_weight": ".down_proj"}

    doc = {
        "format": FORMAT,
        "name": f"generic_{model_type}",
        "verified": False,
        "describes": f"Auto-detected generic HuggingFace {'MoE' if is_moe else 'dense'} fallback for model_type={model_type!r}",
        "match": {"model_type": [model_type]},
        "prefix": prefix,
        "roles": roles,
        "linear_roles": linear_roles,
        "rounding": {
            "onesided": list(spec_src.get("onesided", () if (has_qkv_fused or has_mla) else ("self_attn.v_proj",))),
            "shared_expert_inputs": [],
        },
        "engine_groups": engine_groups,
        "budget": {"groups": budget_groups, "group_patterns": []},
        "architecture": {
            "code_path": "decoder",
            "transformers_module": tf_mod,
            "classes": tf_classes,
            "text_config": tc_key,
            "layer_types": layer_types,
            "default_layer_type": "full_attention",
            "moe": is_moe,
            "experts": experts_cfg,
            "routers": tf_routers,
            **arch_extra,
            "embedding": "embed_tokens.weight",
            "final_norm": "norm.weight",
            "head": head_tensor,
            "drafting": None,
            "no_grad_linears": [],
            "inmemory": False,
        },
        "config_keys": {
            "layers": ["num_hidden_layers"],
            "hidden_size": ["hidden_size"],
            "num_experts": ["num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"],
            "experts_per_token": ["num_experts_per_tok", "top_k", "moe_top_k"],
            "expert_width": ["moe_intermediate_size", "intermediate_size"],
            "drafting_layers": ["mtp_num_hidden_layers"],
        },
        "chat_template": {
            "file": None,
            "turn_start": None,
            "turn_end": None,
            "roles": {"system": "system", "user": "user", "assistant": "assistant", "tool": "tool"},
            "think_start": None,
            "think_end": None,
            "tool_call": {"syntax": None, "start": None, "end": None, "tools_start": None, "tools_end": None},
            "stop": [],
            "thinking_switch": None,
            "effort_switch": None,
        },
        "sampling": {
            "thinking": None,
            "plain": {"temperature": 0.7, "top_p": 0.9},
            "template_kwargs": {},
            "source": "generic HF fallback default [estimated]",
            "think_max_new": 16384,
            "think_max_len": 32768,
        },
        "memory": {
            "kv_bytes_per_token": kv_expr,
            "kv_bytes_per_token_check": None,
            "kv_replicated": kv_replicated,
            "state_gib_per_seq": 0.0,
            "host_side": {
                "contains": [],
                "prefixes": [
                    "model.visual.",
                    "vision_tower.",
                    "multi_modal_projector.",
                    "model.multi_modal_projector.",
                    "mtp.",
                    "language_model.mtp.",
                ],
            },
            "embedding_on_card": "int8row",
            "cards": 1,
            "card_gib": 24,
            "card_after_load_gib": 23.0,
            "reserve_gib": 1.5,
            "load_overhead_gib": 1.0,
            "scoring_cap_gib": 20.0,
            "source": "generic HF fallback [estimated]",
        },
    }
    return ModelSettings(doc, path=None)


def generic_dense_settings(model_type: str, cfg: dict | None = None) -> ModelSettings:
    """Backward-compatible wrapper around ``generic_hf_settings`` for dense HF models."""
    return generic_hf_settings(model_type, cfg)


def for_config(cfg: dict, model_dir=None) -> ModelSettings:
    """the settings file whose match.model_type holds config.json's model_type: the one whose match.template_contains
    all occur in model_dir's chat template, else the one without template_contains (exactly one either way).
    Falls back to auto-detected generic HF CausalLM/MoE settings for standard transformer configs; unknown/exotic
    architectures without standard transformer structure are refused with SettingsError."""
    mt = cfg.get("model_type")
    hits = [s for s in available() if mt in s.model_types]
    if not hits:
        if mt:
            return generic_hf_settings(mt, cfg, model_dir=model_dir).bind(cfg)
        raise SettingsError(f"config.json has no model_type; add a model settings JSON or pass --model-settings FILE")
    pick = [s for s in hits if _template_holds(s, model_dir)] or [s for s in hits if not s.template_contains]
    if not pick:
        raise SettingsError(f"model_type {mt!r}: only {[s.path.name for s in hits]} match it, by chat-template "
                            f"strings the model's template does not hold (or no model directory given)")
    if len(pick) > 1:
        raise SettingsError(f"model_type {mt!r}: matched by several settings files {[s.path.name for s in pick]}")
    return pick[0].bind(cfg)


def for_model(model_dir, file=None) -> ModelSettings:
    """settings of a model directory: `file` when given (it then stays this directory's settings for the process),
    else the one matching its config.json; a second, different `file` for the same directory is an error"""
    d = Path(model_dir).resolve()
    if file is not None:
        s = load(file)
        if d in _MODELS and _MODELS[d].path != s.path:
            raise SettingsError(f"{d}: settings {_MODELS[d].path} already in use, {s.path} given")
        if d not in _MODELS:
            _MODELS[d] = s.bind(json.loads((d / "config.json").read_text())) if s.by_type else s
    if d not in _MODELS:
        _MODELS[d] = for_config(json.loads((d / "config.json").read_text()), d)
    return _MODELS[d]
