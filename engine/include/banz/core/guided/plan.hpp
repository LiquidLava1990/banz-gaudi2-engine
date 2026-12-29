// SPDX-License-Identifier: Apache-2.0
// The answer format of one chat (a JSON schema or "any JSON object"), compiled by the server into a small table of
// nodes: object, array, string, number, integer, fixed values and a choice of nodes. The runner reads the table from the
// request's `guided` field and never sees the schema itself. Text of keys and fixed values is JSON text (escaped).
#pragma once

#include "banz/core/stdio/json_tree.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::guided {

inline constexpr uint32_t kNoNode    = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kUnbounded = std::numeric_limits<uint32_t>::max();
inline constexpr size_t   kMaxNodes  = 4096u;
inline constexpr size_t   kMaxKeys   = 64u;  // named keys of one object: a bit each in the chat's state

enum class NodeKind : uint8_t { Object, Array, String, Number, Integer, Fixed, Choice };

struct Key {
    std::string text;  // the key as it stands between its quotes
    uint32_t    node     = kNoNode;
    bool        required = false;
};

struct Node {
    NodeKind                 kind = NodeKind::Fixed;
    std::vector<Key>         keys;                    // Object: sorted by text
    uint64_t                 required = 0u;           // Object: a bit per required key
    uint32_t                 other    = kNoNode;      // Object: the node of keys not named (none: refused); Array: item
    uint32_t                 min      = 0u;           // Array: items, String: characters
    uint32_t                 max      = kUnbounded;
    std::vector<std::string> values;                  // Fixed: sorted JSON texts
    std::vector<uint32_t>    choices;                 // Choice: no Choice among them
};

struct Plan {
    std::vector<Node> nodes;
    uint32_t          root = 0u;
};

namespace detail {

inline bool read_u32(const stdio::JsonVal& v, std::string_view key, uint32_t absent, uint32_t& out) {
    const stdio::JsonVal* f = v.get(key);
    if (f == nullptr) return (out = absent, true);
    const auto n = f->as_u64();
    if (!n || *n > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(*n);
    return true;
}

inline bool read_kind(const stdio::JsonVal& v, NodeKind& out) {
    static constexpr std::pair<std::string_view, NodeKind> kNames[] = {
        {"object", NodeKind::Object},   {"array", NodeKind::Array}, {"string", NodeKind::String},
        {"number", NodeKind::Number},   {"integer", NodeKind::Integer},
        {"fixed", NodeKind::Fixed},     {"choice", NodeKind::Choice}};
    const stdio::JsonVal* k = v.get("kind");
    if (k == nullptr) return false;
    for (const auto& [name, kind] : kNames) {
        if (k->sval == name) return (out = kind, true);
    }
    return false;
}

inline bool read_keys(const stdio::JsonVal& v, Node& n) {
    const stdio::JsonVal* keys = v.get("keys");
    if (keys == nullptr) return true;
    if (keys->arr.size() > kMaxKeys) return false;
    for (const stdio::JsonVal& k : keys->arr) {
        Key                   key;
        const stdio::JsonVal* text = k.get("text");
        const stdio::JsonVal* need = k.get("required");
        if (text == nullptr || !text->as_str() || !read_u32(k, "node", kNoNode, key.node)) return false;
        key.text     = text->sval;
        key.required = need != nullptr && need->bval;
        n.keys.push_back(std::move(key));
    }
    std::sort(n.keys.begin(), n.keys.end(), [](const Key& a, const Key& b) { return a.text < b.text; });
    for (size_t i = 0u; i < n.keys.size(); ++i) {
        if (i > 0u && n.keys[i].text == n.keys[i - 1u].text) return false;
        if (n.keys[i].required) n.required |= 1ull << i;
    }
    return true;
}

inline bool read_lists(const stdio::JsonVal& v, Node& n) {
    if (const stdio::JsonVal* values = v.get("values"); values != nullptr) {
        for (const stdio::JsonVal& t : values->arr) {
            if (!t.as_str() || t.sval.empty()) return false;
            n.values.push_back(t.sval);
        }
        std::sort(n.values.begin(), n.values.end());
        n.values.erase(std::unique(n.values.begin(), n.values.end()), n.values.end());
    }
    if (const stdio::JsonVal* of = v.get("choices"); of != nullptr) {
        for (const stdio::JsonVal& c : of->arr) {
            const auto id = c.as_u64();
            if (!id) return false;
            n.choices.push_back(static_cast<uint32_t>(std::min<uint64_t>(*id, kNoNode)));
        }
    }
    return true;
}

// Every node a node names exists, a choice names no other choice, and no node is empty of values.
inline bool sound(const Plan& p) {
    const auto there = [&p](uint32_t id) { return id < p.nodes.size(); };
    if (!there(p.root)) return false;
    for (const Node& n : p.nodes) {
        for (const Key& k : n.keys) {
            if (!there(k.node)) return false;
        }
        for (const uint32_t c : n.choices) {
            if (!there(c) || p.nodes[c].kind == NodeKind::Choice) return false;
        }
        if (n.other != kNoNode && !there(n.other)) return false;
        if (n.kind == NodeKind::Array && (n.other == kNoNode || n.min > n.max)) return false;
        if (n.kind == NodeKind::String && n.min > n.max) return false;
        if (n.kind == NodeKind::Fixed && n.values.empty()) return false;
        if (n.kind == NodeKind::Choice && n.choices.empty()) return false;
    }
    return true;
}

}  // namespace detail

// The plan of a request's `guided` object; false: not a plan this runner can follow (the chat is refused).
inline bool parse_plan(std::string_view json, Plan& out) {
    out = Plan{};
    stdio::JsonVal root;
    if (!stdio::JsonParser(json).parse(root)) return false;
    const stdio::JsonVal* nodes = root.get("nodes");
    if (nodes == nullptr || nodes->arr.size() > kMaxNodes || !detail::read_u32(root, "root", 0u, out.root)) return false;
    for (const stdio::JsonVal& v : nodes->arr) {
        Node n;
        if (!detail::read_kind(v, n.kind) || !detail::read_keys(v, n) || !detail::read_lists(v, n) ||
            !detail::read_u32(v, "other", kNoNode, n.other) || !detail::read_u32(v, "min", 0u, n.min) ||
            !detail::read_u32(v, "max", kUnbounded, n.max)) {
            return false;
        }
        out.nodes.push_back(std::move(n));
    }
    return detail::sound(out);
}

}  // namespace banz::core::guided
