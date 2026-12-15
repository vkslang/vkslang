#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

// SPIR-V core binary layout & opcode constants (SPIR-V 1.6 specification).
inline constexpr std::uint32_t kSpirvMagic               = 0x07230203u;
inline constexpr std::size_t   kSpirvHeaderWords         = 5u;
inline constexpr std::uint16_t kOpName                   = 5u;
inline constexpr std::uint16_t kOpMemberName             = 6u;
inline constexpr std::uint16_t kOpEntryPoint             = 15u;
inline constexpr std::uint16_t kOpExecutionMode          = 16u;
inline constexpr std::uint16_t kOpTypeBool               = 20u;
inline constexpr std::uint16_t kOpTypeInt                = 21u;
inline constexpr std::uint16_t kOpTypeFloat              = 22u;
inline constexpr std::uint16_t kOpTypeVector             = 23u;
inline constexpr std::uint16_t kOpTypeArray              = 28u;
inline constexpr std::uint16_t kOpTypeStruct             = 30u;
inline constexpr std::uint16_t kOpTypePointer            = 32u;
inline constexpr std::uint16_t kOpTypeForwardPointer     = 39u;
inline constexpr std::uint16_t kOpConstant               = 43u;
inline constexpr std::uint16_t kOpSpecConstant           = 50u;
inline constexpr std::uint16_t kOpVariable               = 59u;
inline constexpr std::uint16_t kOpDecorate               = 71u;
inline constexpr std::uint16_t kOpMemberDecorate         = 72u;
inline constexpr std::uint16_t kOpExecutionModeId        = 331u;

inline constexpr std::uint32_t kExecModelGLCompute       = 5u;
inline constexpr std::uint32_t kExecModeLocalSize        = 17u;
inline constexpr std::uint32_t kExecModeLocalSizeId      = 38u;
inline constexpr std::uint32_t kDecorationArrayStride    = 6u;
inline constexpr std::uint32_t kStorageFunction          = 7u;
inline constexpr std::uint32_t kStoragePushConstant      = 9u;
inline constexpr std::uint32_t kStoragePhysStorageBuffer = 5349u;
inline constexpr std::uint32_t kDecorationOffset         = 35u;
inline constexpr std::uint32_t kMaxPushBytes             = 256u;
inline constexpr std::uint32_t kMaxFunctionArrayElems    = 64u;
inline constexpr std::size_t   kWordsPerOutputLine       = 8u;

inline constexpr std::uint64_t kFnvOffsetBasis64         = 0xCBF29CE484222325ULL;
inline constexpr std::uint64_t kFnvPrime64               = 0x00000100000001B3ULL;

struct FileCloser {
    // Closes an owned C FILE stream on scope exit.
    void operator()(std::FILE* file) const noexcept {
        if (file != nullptr) std::fclose(file);
    }
};
using UniqueFile = std::unique_ptr<std::FILE, FileCloser>;

enum class SpvKind : std::uint8_t {
    Unknown = 0,
    Bool,
    Int,
    Float,
    Vector,
    Array,
    Struct,
    Pointer,
    ForwardPointer,
};

struct SpvMemberMeta {
    std::uint32_t type_id = 0u;
    std::uint32_t offset = 0u;
    bool has_offset = false;
    std::string name{};
};

struct SpvTypeNode {
    SpvKind kind = SpvKind::Unknown;
    std::uint32_t bit_width = 0u;
    std::uint32_t signedness = 0u;
    std::uint32_t elem_type = 0u;
    std::uint32_t count = 0u;
    std::uint32_t count_id = 0u;
    std::uint32_t array_stride = 0u;
    std::uint32_t storage_class = 0u;
    std::vector<SpvMemberMeta> members{};
};

struct SpvVarNode {
    std::uint32_t ptr_type_id = 0u;
    std::uint32_t storage_class = 0u;
};

struct SpvEntryInfo {
    std::uint32_t fn_id = 0u;
    std::string name{};
    std::vector<std::uint32_t> iface_ids{};
};

struct SpvExecMode {
    std::uint32_t fn_id = 0u;
    bool is_id = false;
    std::array<std::uint32_t, 3> vals{1u, 1u, 1u};
};

struct ScalarSpec {
    SpvKind kind;
    std::uint32_t bits;
    std::uint32_t sign;
    std::string_view cpp_name;
    std::string_view ptr_alias;
    std::uint32_t bytes;
    std::uint32_t align;
};

template <typename T>
consteval ScalarSpec scalar_spec(SpvKind kind, std::uint32_t bits, std::uint32_t sign,
                                 std::string_view cpp_name, std::string_view ptr_alias) noexcept {
    return {kind, bits, sign, cpp_name, ptr_alias,
            static_cast<std::uint32_t>(sizeof(T)), static_cast<std::uint32_t>(alignof(T))};
}

inline constexpr std::array kScalarSpecs{
    scalar_spec<std::uint8_t> (SpvKind::Int,    8u, 0u, "std::uint8_t",  "U8Ptr"),
    scalar_spec<std::int8_t>  (SpvKind::Int,    8u, 1u, "std::int8_t",   "U8Ptr"),
    scalar_spec<std::uint16_t>(SpvKind::Int,   16u, 0u, "std::uint16_t", "U16Ptr"),
    scalar_spec<std::int16_t> (SpvKind::Int,   16u, 1u, "std::int16_t",  "U16Ptr"),
    scalar_spec<std::uint32_t>(SpvKind::Int,   32u, 0u, "std::uint32_t", "U32Ptr"),
    scalar_spec<std::int32_t> (SpvKind::Int,   32u, 1u, "std::int32_t",  "I32Ptr"),
    scalar_spec<std::uint64_t>(SpvKind::Int,   64u, 0u, "std::uint64_t", "U64Ptr"),
    scalar_spec<std::int64_t> (SpvKind::Int,   64u, 1u, "std::int64_t",  "U64Ptr"),
    scalar_spec<std::uint16_t>(SpvKind::Float, 16u, 0u, "std::uint16_t", "HalfPtr"),
    scalar_spec<float>        (SpvKind::Float, 32u, 0u, "float",         "FloatPtr"),
    scalar_spec<double>       (SpvKind::Float, 64u, 0u, "double",        "DeviceAddr"),
};
inline constexpr ScalarSpec kBf16Spec =
    scalar_spec<std::uint16_t>(SpvKind::Struct, 16u, 0u, "std::uint16_t", "Bf16Ptr");

struct ResolvedType {
    std::string unqual_cpp{};
    std::string qual_cpp{};
    std::string base_struct_name{};
    std::string spec_suffix{};
    std::uint32_t scalar_bytes = 0u;
    std::uint32_t scalar_align = 1u;
    std::uint32_t cpp_sizeof = 0u;
    std::uint32_t cpp_align = 1u;
    bool is_user_struct = false;
};

struct KernelParam {
    ResolvedType type{};
    std::uint32_t offset = 0u;
    std::string name{};
};

struct EmittedStruct {
    std::uint64_t layout_hash = 0ULL;
    std::string cpp_name{};
    std::string code{};
};

// Updates a 64-bit FNV-1a hash with raw bytes.
[[nodiscard]] constexpr std::uint64_t fnv1a_bytes(std::uint64_t hash, std::string_view text) noexcept {
    for (unsigned char ch : text) {
        hash ^= static_cast<std::uint64_t>(ch);
        hash *= kFnvPrime64;
    }
    return hash;
}

// Updates a 64-bit FNV-1a hash with a 32-bit unsigned integer.
[[nodiscard]] constexpr std::uint64_t fnv1a_u32(std::uint64_t hash, std::uint32_t val) noexcept {
    for (std::uint32_t shift = 0u; shift < 32u; shift += 8u) {
        hash ^= static_cast<std::uint64_t>((val >> shift) & 0xFFu);
        hash *= kFnvPrime64;
    }
    return hash;
}

// Rounds value up to the next power-of-two alignment multiple.
[[nodiscard]] constexpr std::uint32_t align_up_u32(std::uint32_t value, std::uint32_t align) noexcept {
    return (value + align - 1u) & ~(align - 1u);
}

// Appends a hash-guarded ODR #ifndef / static_assert block to out.
void append_odr_block(std::string& out, std::string_view guard, std::uint64_t hash,
                      std::string_view body, std::string_view label) noexcept {
    std::array<char, 24> hex{};
    std::snprintf(hex.data(), hex.size(), "0x%016llxULL", static_cast<unsigned long long>(hash));
    out += "#ifndef ";
    out += guard;
    out += "\n#define ";
    out += guard;
    out += ' ';
    out += hex.data();
    out += '\n';
    out += body;
    out += "#else\nstatic_assert(";
    out += guard;
    out += " == ";
    out += hex.data();
    out += ", \"ODR layout mismatch across shaders for ";
    out += label;
    out += "\");\n#endif\n";
}

// Reads an entire file into a byte string (returns false if missing or empty).
[[nodiscard]] bool read_file_bytes(const char* path, std::string& out_bytes) noexcept {
    UniqueFile file{std::fopen(path, "rb")};
    if (!file || std::fseek(file.get(), 0, SEEK_END) != 0) return false;
    const long len = std::ftell(file.get());
    if (len <= 0 || std::fseek(file.get(), 0, SEEK_SET) != 0) return false;
    out_bytes.resize(static_cast<std::size_t>(len));
    return std::fread(out_bytes.data(), 1u, out_bytes.size(), file.get()) == out_bytes.size();
}

// Reads an entire binary SPIR-V file into a 32-bit little-endian word vector.
[[nodiscard]] bool read_spv_words(const char* path, std::vector<std::uint32_t>& out_words) noexcept {
    std::string bytes{};
    if (!read_file_bytes(path, bytes) || (bytes.size() % sizeof(std::uint32_t)) != 0u) return false;
    out_words.resize(bytes.size() / sizeof(std::uint32_t));
    std::memcpy(out_words.data(), bytes.data(), bytes.size());
    return true;
}

// Extracts a NUL-terminated literal string from a SPIR-V instruction word span, advancing word_idx past it.
[[nodiscard]] std::string decode_spv_string(std::span<const std::uint32_t> inst, std::size_t& word_idx) noexcept {
    std::string result{};
    while (word_idx < inst.size()) {
        const std::uint32_t word = inst[word_idx++];
        for (std::uint32_t byte_i = 0u; byte_i < 4u; ++byte_i) {
            const char ch = static_cast<char>((word >> (byte_i * 8u)) & 0xFFu);
            if (ch == '\0') return result;
            result.push_back(ch);
        }
    }
    return result;
}

// Strips Slang layout suffixes (_natural, _scalar, _std430, _std140, and trailing _0 disambiguators).
[[nodiscard]] std::string strip_slang_suffix(std::string_view name) noexcept {
    constexpr std::array<std::string_view, 4> kTags{"_natural", "_scalar", "_std430", "_std140"};
    const auto ends_with_tag = [&](std::string_view s) noexcept {
        return std::ranges::any_of(kTags, [&](std::string_view t) { return s.size() > t.size() && s.ends_with(t); });
    };
    while (true) {
        if (const std::size_t u = name.rfind('_'); u != std::string_view::npos && u + 1u < name.size() &&
            std::ranges::all_of(name.substr(u + 1u), [](char c) { return c >= '0' && c <= '9'; }) &&
            ends_with_tag(name.substr(0u, u))) {
            name.remove_suffix(name.size() - u);
        }
        bool stripped = false;
        for (std::string_view tag : kTags) {
            if (name.size() > tag.size() && name.ends_with(tag)) {
                name.remove_suffix(tag.size());
                stripped = true;
            }
        }
        if (!stripped) return std::string{name};
    }
}

// Splits a comma-separated specialization list ("KvK8V8,NoRotation,QuestPages") into tokens.
[[nodiscard]] std::vector<std::string> split_csv(std::string_view csv) noexcept {
    std::vector<std::string> items{};
    for (std::size_t pos = 0u; pos < csv.size();) {
        const std::size_t comma = csv.find(',', pos);
        const std::size_t end = (comma == std::string_view::npos) ? csv.size() : comma;
        if (end > pos) items.emplace_back(csv.substr(pos, end - pos));
        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
    }
    return items;
}

[[nodiscard]] constexpr bool is_ident_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

[[nodiscard]] constexpr bool is_valid_cpp_ident(std::string_view name) noexcept {
    return !name.empty() && !(name.front() >= '0' && name.front() <= '9') &&
           std::ranges::all_of(name, is_ident_char);
}

[[nodiscard]] constexpr bool has_word_at(std::string_view text, std::size_t pos, std::string_view word) noexcept {
    return pos + word.size() <= text.size() &&
           text.substr(pos, word.size()) == word &&
           (pos == 0u || !is_ident_char(text[pos - 1u])) &&
           (pos + word.size() == text.size() || !is_ident_char(text[pos + word.size()]));
}

[[nodiscard]] constexpr bool skip_balanced(std::string_view s, std::size_t& pos, char open, char close) noexcept {
    if (pos >= s.size() || s[pos] != open) return false;
    int depth = 1;
    for (++pos; pos < s.size() && depth > 0; ++pos) {
        if (s[pos] == open) ++depth;
        else if (s[pos] == close) --depth;
    }
    return depth == 0;
}

// Converts snake_case (or camelCase) to PascalCase matching CMake _slang_to_pascal.
[[nodiscard]] std::string to_pascal(std::string_view ident) noexcept {
    std::string res{};
    res.reserve(ident.size());
    bool cap_next = true;
    for (unsigned char ch : ident) {
        if (ch == '_') {
            cap_next = true;
            continue;
        }
        res.push_back(static_cast<char>((cap_next && ch >= 'a' && ch <= 'z') ? (ch - ('a' - 'A')) : ch));
        cap_next = false;
    }
    return res;
}

// Returns true if entry_name's Slang signature in src_path declares any `uniform` parameter.
[[nodiscard]] bool source_declares_uniform_params(std::string_view src_path, std::string_view entry_name) noexcept {
    if (src_path.empty() || entry_name.empty()) return false;
    std::string src{};
    if (!read_file_bytes(std::string{src_path}.c_str(), src)) return false;

    for (std::size_t i = 0u; i < src.size();) {
        if (i + 1u < src.size() && src[i] == '/' && src[i + 1u] == '/') {
            while (i < src.size() && src[i] != '\n') src[i++] = ' ';
        } else if (i + 1u < src.size() && src[i] == '/' && src[i + 1u] == '*') {
            src[i++] = ' ';
            src[i++] = ' ';
            while (i < src.size() && !(i + 1u < src.size() && src[i] == '*' && src[i + 1u] == '/')) src[i++] = ' ';
            if (i + 1u < src.size()) { src[i++] = ' '; src[i++] = ' '; }
        } else if (src[i] == '"') {
            src[i++] = ' ';
            while (i < src.size() && src[i] != '"') {
                if (src[i] == '\\' && i + 1u < src.size()) src[i++] = ' ';
                src[i++] = ' ';
            }
            if (i < src.size()) src[i++] = ' ';
        } else {
            ++i;
        }
    }

    const auto skip_ws = [&](std::size_t p) noexcept {
        while (p < src.size() && static_cast<unsigned char>(src[p]) <= ' ') ++p;
        return p;
    };

    for (std::size_t pos = src.find(entry_name); pos != std::string::npos; pos = src.find(entry_name, pos + 1u)) {
        if (!has_word_at(src, pos, entry_name)) continue;
        std::size_t back = pos;
        while (back > 0u && static_cast<unsigned char>(src[back - 1u]) <= ' ') --back;
        if (back < 4u || !has_word_at(src, back - 4u, "void")) continue;

        std::size_t cur = skip_ws(pos + entry_name.size());
        if (cur < src.size() && src[cur] == '<') {
            if (!skip_balanced(src, cur, '<', '>')) continue;
            cur = skip_ws(cur);
        }
        const std::size_t p_open = cur + 1u;
        if (!skip_balanced(src, cur, '(', ')')) continue;
        const std::string_view params = std::string_view{src}.substr(p_open, cur - 1u - p_open);
        if (cur = skip_ws(cur); cur >= src.size() || src[cur] != '{') continue;

        for (std::size_t up = params.find("uniform"); up != std::string_view::npos; up = params.find("uniform", up + 1u)) {
            if (has_word_at(params, up, "uniform")) return true;
        }
        return false;
    }
    return false;
}

// Sanitizes a SPIR-V uniform parameter name into a non-colliding C++ member identifier.
[[nodiscard]] std::string sanitize_param_ident(std::string_view raw, std::size_t idx,
                                               std::span<const KernelParam> used) noexcept {
    constexpr std::array<std::string_view, 63> kReserved{
        "tie",
        "alignas", "alignof", "auto", "bool", "break", "case", "catch", "char", "class",
        "const", "consteval", "constexpr", "constinit", "continue", "default", "delete", "do",
        "double", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
        "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new",
        "noexcept", "nullptr", "operator", "private", "protected", "public", "register",
        "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this", "throw",
        "true", "try", "typedef", "typeid", "typename", "union",
    };
    const auto is_free = [&](std::string_view cand) noexcept {
        return is_valid_cpp_ident(cand) &&
               std::ranges::find(kReserved, cand) == kReserved.end() &&
               std::ranges::none_of(used, [&](const KernelParam& p) { return p.name == cand; });
    };
    if (is_free(raw)) return std::string{raw};
    std::string fallback = "arg" + std::to_string(idx);
    while (!is_free(fallback)) fallback.push_back('_');
    return fallback;
}

class SpvReflector {
public:
    // Parses SPIR-V instructions into flat ID-indexed tables and binds entry_name.
    [[nodiscard]] bool parse(std::span<const std::uint32_t> words, std::string_view entry_name,
                             std::string_view specialize_csv) noexcept {
        if (words.size() < kSpirvHeaderWords || words[0] != kSpirvMagic) return false;
        const std::uint32_t bound = words[3];
        if (bound == 0u || bound > (1u << 22)) return false;

        _names.assign(bound, {});
        _types.assign(bound, {});
        _consts.assign(bound, 0u);
        _vars.assign(bound, {});
        _resolved.assign(bound, {});
        _resolved_done.assign(bound, false);
        _entries.clear();
        _exec_modes.clear();
        _spec_tokens = split_csv(specialize_csv);

        for (std::size_t cursor = kSpirvHeaderWords; cursor < words.size();) {
            const std::uint32_t inst_hdr = words[cursor];
            const std::uint32_t word_count = inst_hdr >> 16u;
            const std::uint16_t opcode = static_cast<std::uint16_t>(inst_hdr & 0xFFFFu);
            if (word_count == 0u || cursor + word_count > words.size()) return false;
            if (!handle_instruction(opcode, words.subspan(cursor, word_count))) return false;
            cursor += word_count;
        }
        return finalize_entry_point(entry_name);
    }

    // Verifies no Function-scope local array has >= 64 elements (preventing register spills to local memory).
    [[nodiscard]] bool check_no_function_spills(std::string_view src_path, std::string_view entry_name) const noexcept {
        for (std::size_t id = 1u; id < _vars.size(); ++id) {
            const SpvVarNode& var = _vars[id];
            if (var.storage_class != kStorageFunction || var.ptr_type_id >= _types.size()) continue;
            const SpvTypeNode& ptr_t = _types[var.ptr_type_id];
            if (ptr_t.kind != SpvKind::Pointer || ptr_t.elem_type >= _types.size()) continue;
            const SpvTypeNode& pointee = _types[ptr_t.elem_type];
            if (pointee.kind == SpvKind::Array && pointee.count >= kMaxFunctionArrayElems) {
                std::fprintf(stderr, "spv_header_gen: Large Function-scope array spill (%u elems, var '%s') in %.*s (%.*s)\n",
                             pointee.count, _names[id].c_str(),
                             static_cast<int>(src_path.size()), src_path.data(),
                             static_cast<int>(entry_name.size()), entry_name.data());
                return false;
            }
        }
        return true;
    }

    // Reflects push constants + PSB structs and writes the C++23 kernel header.
    [[nodiscard]] bool emit_header(const char* hdr_path, std::span<const std::uint32_t> words,
                                   std::string_view src_path, std::string_view entry_name,
                                   std::string_view shader_name, std::string_view vn_ident) noexcept {
        std::vector<KernelParam> params{};
        std::uint32_t total_push_bytes = 0u;
        if (!reflect_interface(src_path, entry_name, params, total_push_bytes)) return false;
        return write_header(hdr_path, words, src_path, entry_name, shader_name, vn_ident, params, total_push_bytes);
    }

private:
    std::vector<std::string> _names{};
    std::vector<SpvTypeNode> _types{};
    std::vector<std::uint32_t> _consts{};
    std::vector<SpvVarNode> _vars{};
    std::vector<ResolvedType> _resolved{};
    std::vector<bool> _resolved_done{};
    std::vector<SpvEntryInfo> _entries{};
    std::vector<SpvExecMode> _exec_modes{};
    std::vector<std::string> _spec_tokens{};
    std::vector<EmittedStruct> _emitted_structs{};

    std::array<std::uint32_t, 3> _wg_size{1u, 1u, 1u};
    std::uint32_t _push_struct_id = 0u;

    void ensure_member_slot(std::uint32_t struct_id, std::uint32_t member_idx) noexcept {
        std::vector<SpvMemberMeta>& members = _types[struct_id].members;
        if (members.size() <= member_idx) members.resize(static_cast<std::size_t>(member_idx) + 1u);
    }

    [[nodiscard]] bool handle_instruction(std::uint16_t opcode, std::span<const std::uint32_t> inst) noexcept {
        const std::size_t bound = _types.size();
        switch (opcode) {
            case kOpName: {
                if (inst.size() >= 3u && inst[1] < bound) {
                    std::size_t idx = 2u;
                    _names[inst[1]] = decode_spv_string(inst, idx);
                }
                return true;
            }
            case kOpMemberName: {
                if (inst.size() >= 4u && inst[1] < bound) {
                    ensure_member_slot(inst[1], inst[2]);
                    std::size_t idx = 3u;
                    _types[inst[1]].members[inst[2]].name = decode_spv_string(inst, idx);
                }
                return true;
            }
            case kOpEntryPoint: {
                if (inst.size() >= 4u && inst[1] == kExecModelGLCompute) {
                    std::size_t idx = 3u;
                    std::string ep_name = decode_spv_string(inst, idx);
                    _entries.push_back({inst[2], std::move(ep_name),
                                        {inst.begin() + static_cast<std::ptrdiff_t>(idx), inst.end()}});
                }
                return true;
            }
            case kOpExecutionMode:
            case kOpExecutionModeId: {
                const bool is_id = (opcode == kOpExecutionModeId);
                const std::uint32_t wanted = is_id ? kExecModeLocalSizeId : kExecModeLocalSize;
                if (inst.size() >= 6u && inst[2] == wanted) {
                    _exec_modes.push_back({inst[1], is_id, {inst[3], inst[4], inst[5]}});
                }
                return true;
            }
            case kOpDecorate: {
                if (inst.size() >= 4u && inst[1] < bound && inst[2] == kDecorationArrayStride) {
                    _types[inst[1]].array_stride = inst[3];
                }
                return true;
            }
            case kOpMemberDecorate: {
                if (inst.size() >= 5u && inst[1] < bound && inst[3] == kDecorationOffset) {
                    ensure_member_slot(inst[1], inst[2]);
                    _types[inst[1]].members[inst[2]].offset = inst[4];
                    _types[inst[1]].members[inst[2]].has_offset = true;
                }
                return true;
            }
            case kOpTypeBool: {
                if (inst.size() < 2u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Bool;
                return true;
            }
            case kOpTypeInt: {
                if (inst.size() < 4u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Int;
                _types[inst[1]].bit_width = inst[2];
                _types[inst[1]].signedness = inst[3];
                return true;
            }
            case kOpTypeFloat: {
                if (inst.size() < 3u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Float;
                _types[inst[1]].bit_width = inst[2];
                return true;
            }
            case kOpTypeVector: {
                if (inst.size() < 4u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Vector;
                _types[inst[1]].elem_type = inst[2];
                _types[inst[1]].count = inst[3];
                return true;
            }
            case kOpTypeArray: {
                if (inst.size() < 4u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Array;
                _types[inst[1]].elem_type = inst[2];
                _types[inst[1]].count_id = inst[3];
                return true;
            }
            case kOpTypeStruct: {
                if (inst.size() < 2u || inst[1] >= bound) return false;
                SpvTypeNode& node = _types[inst[1]];
                node.kind = SpvKind::Struct;
                const std::size_t member_count = inst.size() - 2u;
                node.members.resize(member_count);
                for (std::size_t m_idx = 0u; m_idx < member_count; ++m_idx) {
                    node.members[m_idx].type_id = inst[2u + m_idx];
                }
                return true;
            }
            case kOpTypePointer: {
                if (inst.size() < 4u || inst[1] >= bound) return false;
                _types[inst[1]].kind = SpvKind::Pointer;
                _types[inst[1]].storage_class = inst[2];
                _types[inst[1]].elem_type = inst[3];
                return true;
            }
            case kOpTypeForwardPointer: {
                if (inst.size() < 3u || inst[1] >= bound) return false;
                if (_types[inst[1]].kind == SpvKind::Unknown) {
                    _types[inst[1]].kind = SpvKind::ForwardPointer;
                    _types[inst[1]].storage_class = inst[2];
                }
                return true;
            }
            case kOpConstant:
            case kOpSpecConstant: {
                if (inst.size() >= 4u && inst[2] < bound) _consts[inst[2]] = inst[3];
                return true;
            }
            case kOpVariable: {
                if (inst.size() >= 4u && inst[2] < bound) _vars[inst[2]] = {inst[1], inst[3]};
                return true;
            }
            default:
                return true;
        }
    }

    // Resolves array lengths, matches the target compute entry point, and binds its LocalSize + PushConstant block.
    [[nodiscard]] bool finalize_entry_point(std::string_view entry_name) noexcept {
        if (_entries.empty()) return false;
        for (SpvTypeNode& node : _types) {
            if (node.kind == SpvKind::Array && node.count_id < _consts.size()) {
                node.count = _consts[node.count_id];
            }
        }

        const SpvEntryInfo* chosen = nullptr;
        for (const SpvEntryInfo& ep : _entries) {
            if (ep.name == entry_name || (ep.fn_id < _names.size() && _names[ep.fn_id] == entry_name)) {
                chosen = &ep;
                break;
            }
        }
        if (!chosen) {
            if (_entries.size() != 1u) return false;
            chosen = &_entries.front();
        }

        for (const SpvExecMode& em : _exec_modes) {
            if (em.fn_id != chosen->fn_id) continue;
            if (!em.is_id) {
                _wg_size = em.vals;
            } else {
                for (std::size_t axis = 0u; axis < 3u; ++axis) {
                    const std::uint32_t cid = em.vals[axis];
                    if (cid < _consts.size() && _consts[cid] > 0u) _wg_size[axis] = _consts[cid];
                }
            }
        }

        for (std::uint32_t var_id : chosen->iface_ids) {
            if (var_id >= _vars.size()) continue;
            const SpvVarNode& var = _vars[var_id];
            if (var.storage_class != kStoragePushConstant || var.ptr_type_id >= _types.size()) continue;
            const SpvTypeNode& ptr_t = _types[var.ptr_type_id];
            if (ptr_t.kind == SpvKind::Pointer && ptr_t.elem_type < _types.size() &&
                _types[ptr_t.elem_type].kind == SpvKind::Struct) {
                _push_struct_id = ptr_t.elem_type;
                break;
            }
        }
        return true;
    }

    [[nodiscard]] bool is_bf16_struct(std::uint32_t id) const noexcept {
        if (id >= _types.size() || _types[id].kind != SpvKind::Struct) return false;
        const std::string base = strip_slang_suffix(_names[id]);
        return base == "bf16" || base == "bfloat16_t";
    }

    [[nodiscard]] const ScalarSpec* classify_scalar(std::uint32_t id) const noexcept {
        if (id >= _types.size()) return nullptr;
        if (is_bf16_struct(id)) return &kBf16Spec;
        const SpvTypeNode& n = _types[id];
        const std::uint32_t sign = (n.kind == SpvKind::Int && n.signedness != 0u) ? 1u : 0u;
        for (const ScalarSpec& s : kScalarSpecs) {
            if (s.kind == n.kind && s.bits == n.bit_width && s.sign == sign) return &s;
        }
        return nullptr;
    }

    [[nodiscard]] std::string resolve_bda_ptr_alias(const SpvTypeNode& ptr_node) const noexcept {
        if (ptr_node.kind == SpvKind::ForwardPointer || ptr_node.elem_type >= _types.size()) return "DeviceAddr";
        if (const ScalarSpec* s = classify_scalar(ptr_node.elem_type)) return std::string{s->ptr_alias};
        const SpvTypeNode& pt = _types[ptr_node.elem_type];
        if (pt.kind == SpvKind::Vector && pt.count >= 2u && pt.count <= 4u && pt.elem_type < _types.size()) {
            const SpvTypeNode& comp = _types[pt.elem_type];
            if (comp.kind == SpvKind::Float && comp.bit_width == 32u) {
                return "Float" + std::to_string(pt.count) + "Ptr";
            }
            if (comp.kind == SpvKind::Int && comp.bit_width == 32u && comp.signedness == 0u) {
                return "Uvec" + std::to_string(pt.count) + "Ptr";
            }
        }
        return "DeviceAddr";
    }

    // Recursively resolves any SPIR-V push-constant or PSB type into its C++23 representation and scalar layout.
    [[nodiscard]] bool resolve_type(std::uint32_t type_id, ResolvedType& out, bool silent = false) noexcept {
        if (type_id >= _types.size()) return false;
        if (_resolved_done[type_id]) {
            out = _resolved[type_id];
            return true;
        }

        if (const ScalarSpec* s = classify_scalar(type_id)) {
            out = {std::string{s->cpp_name}, std::string{s->cpp_name}, {}, {},
                   s->bytes, s->align, s->bytes, s->align, false};
            _resolved[type_id] = out;
            _resolved_done[type_id] = true;
            return true;
        }

        const SpvTypeNode& node = _types[type_id];
        switch (node.kind) {
            case SpvKind::Vector: {
                if (node.elem_type >= _types.size() || node.count < 2u || node.count > 4u) return false;
                const SpvTypeNode& comp = _types[node.elem_type];
                std::string prefix{};
                if (comp.kind == SpvKind::Float && comp.bit_width == 32u) prefix = "Float";
                else if (comp.kind == SpvKind::Int && comp.bit_width == 32u) prefix = comp.signedness ? "Int" : "Uint";
                else return false;
                const std::string name = prefix + std::to_string(node.count);
                const std::uint32_t bytes = node.count * 4u;
                out = {name, "vkrt::slang::" + name, {}, {}, bytes, 4u, bytes, 4u, false};
                break;
            }
            case SpvKind::Array: {
                ResolvedType elem{};
                if (node.count == 0u || !resolve_type(node.elem_type, elem, silent)) return false;
                if (node.count > 1u && node.array_stride != 0u && node.array_stride != elem.cpp_sizeof) {
                    if (!silent) {
                        std::fprintf(stderr, "spv_header_gen: ArrayStride mismatch (%u vs C++ sizeof %u)\n",
                                     node.array_stride, elem.cpp_sizeof);
                    }
                    return false;
                }
                const std::string cnt = std::to_string(node.count);
                const std::uint32_t cpp_bytes = elem.cpp_sizeof * node.count;
                const std::uint32_t sc_bytes = elem.cpp_sizeof * (node.count - 1u) + elem.scalar_bytes;
                out = {"std::array<" + elem.unqual_cpp + ", " + cnt + ">",
                       "std::array<" + elem.qual_cpp + ", " + cnt + ">",
                       {}, {}, sc_bytes, elem.scalar_align, cpp_bytes, elem.cpp_align, false};
                break;
            }
            case SpvKind::Pointer:
            case SpvKind::ForwardPointer: {
                if (node.storage_class != kStoragePhysStorageBuffer) return false;
                const std::string alias = resolve_bda_ptr_alias(node);
                out = {alias, "vkrt::slang::" + alias, {}, {}, 8u, 8u, 8u, 8u, false};
                break;
            }
            case SpvKind::Struct: {
                if (!resolve_struct_type(type_id, node, out, silent)) return false;
                break;
            }
            default:
                return false;
        }

        _resolved[type_id] = out;
        _resolved_done[type_id] = true;
        return true;
    }

    // Resolves either a canonical vkrt::DeviceView or emits a hash-guarded user Slang struct.
    [[nodiscard]] bool resolve_struct_type(std::uint32_t type_id, const SpvTypeNode& node,
                                           ResolvedType& out, bool silent = false) noexcept {
        if (node.members.empty()) return false;
        const std::string base = strip_slang_suffix(_names[type_id]);

        // 1. Slang synthetic fixed-size array wrapper (_Array_natural_T<N>).
        if (base.starts_with("_Array_") && node.members.size() == 1u) {
            return resolve_type(node.members[0].type_id, out, silent);
        }

        // 2. Canonical N-D GPU view: DeviceView<T, Rank> { T* data; uint shape[Rank]; }.
        if (base == "DeviceView" && node.members.size() == 2u) {
            const SpvTypeNode& m0 = _types[node.members[0].type_id];
            std::uint32_t m1_id = node.members[1].type_id;
            if (m1_id < _types.size() && _types[m1_id].kind == SpvKind::Struct && _types[m1_id].members.size() == 1u) {
                m1_id = _types[m1_id].members[0].type_id;
            }
            const SpvTypeNode& m1 = _types[m1_id];
            const std::uint32_t rank = (m1.kind == SpvKind::Array) ? m1.count : 1u;
            if (rank >= 1u &&
                (m0.kind == SpvKind::Pointer || m0.kind == SpvKind::ForwardPointer) &&
                m0.storage_class == kStoragePhysStorageBuffer) {
                const ScalarSpec* elem_spec = classify_scalar(m0.elem_type);
                const std::string_view elem_cpp = elem_spec ? elem_spec->cpp_name : "std::byte";
                const std::string unq = "DeviceView<" + std::string{elem_cpp} + ", " + std::to_string(rank) + ">";
                const std::uint32_t sc_bytes = 8u + rank * 4u;
                out = {unq, "vkrt::" + unq, base, {}, sc_bytes, 8u, (sc_bytes + 7u) & ~7u, 8u, false};
                return true;
            }
        }

        // 3. General user-defined Slang struct: resolve all member types first (topological order).
        std::vector<ResolvedType> m_types(node.members.size());
        const std::string struct_label = base.empty() ? ("SlangStruct" + std::to_string(type_id)) : base;
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            const SpvMemberMeta& mem = node.members[idx];
            const std::string field_label = mem.name.empty() ? ("field_" + std::to_string(idx)) : mem.name;
            if (!silent && mem.type_id < _types.size() && _types[mem.type_id].kind == SpvKind::Bool) {
                std::fprintf(stderr,
                             "spv_header_gen: Unsupported bool field %s::%s in push-constant struct (use uint instead)\n",
                             struct_label.c_str(), field_label.c_str());
                return false;
            }
            if (!resolve_type(mem.type_id, m_types[idx], silent)) {
                if (!silent) {
                    std::fprintf(stderr,
                                 "spv_header_gen: Unsupported field type in push-constant struct %s::%s\n",
                                 struct_label.c_str(), field_label.c_str());
                }
                return false;
            }
            if (!silent && m_types[idx].scalar_bytes < 4u) {
                std::fprintf(stderr,
                             "spv_header_gen: Sub-32-bit field %s::%s (%u B) is not allowed in push-constant structs "
                             "(use 32-bit types such as uint/int/float)\n",
                             struct_label.c_str(), field_label.c_str(), m_types[idx].scalar_bytes);
                return false;
            }
        }

        std::string spec_suffix{};
        for (const ResolvedType& mt : m_types) {
            if (!mt.base_struct_name.empty() &&
                std::ranges::find(_spec_tokens, mt.base_struct_name) != _spec_tokens.end()) {
                spec_suffix += "_" + mt.base_struct_name;
            } else if (mt.is_user_struct) {
                spec_suffix += mt.spec_suffix;
            }
        }
        const std::string cpp_name = (base.empty() ? ("SlangStruct" + std::to_string(type_id)) : base) + spec_suffix;
        if (silent) {
            if (!is_valid_cpp_ident(cpp_name)) return false;
            for (const SpvMemberMeta& mem : node.members) {
                if (!mem.name.empty() && !is_valid_cpp_ident(mem.name)) return false;
            }
        }

        std::uint32_t scalar_align = 1u;
        std::uint32_t cpp_align = 1u;
        std::uint32_t cpp_cursor = 0u;
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            const SpvMemberMeta& mem = node.members[idx];
            const ResolvedType& mt = m_types[idx];
            scalar_align = std::max(scalar_align, mt.scalar_align);
            cpp_align = std::max(cpp_align, mt.cpp_align);
            cpp_cursor = align_up_u32(cpp_cursor, mt.cpp_align);
            if (!mem.has_offset || cpp_cursor != mem.offset) {
                if (!silent) {
                    std::fprintf(stderr,
                                 "spv_header_gen: C++ field offset mismatch in %s::%s (C++ %u vs SPIR-V %u)%s\n",
                                 cpp_name.c_str(), mem.name.c_str(), cpp_cursor, mem.offset,
                                 (mem.has_offset && cpp_cursor > mem.offset)
                                     ? "; reorder 4B fields before 8B-aligned Span/structs (or add uint _pad)"
                                     : "");
                }
                return false;
            }
            cpp_cursor += mt.cpp_sizeof;
        }
        const std::uint32_t scalar_bytes = node.members.back().offset + m_types.back().scalar_bytes;
        const std::uint32_t cpp_sizeof = align_up_u32(cpp_cursor, cpp_align);

        std::uint64_t hash = kFnvOffsetBasis64;
        hash = fnv1a_bytes(hash, cpp_name);
        hash = fnv1a_u32(hash, scalar_bytes);
        hash = fnv1a_u32(hash, scalar_align);
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            hash = fnv1a_bytes(hash, node.members[idx].name);
            hash = fnv1a_bytes(hash, m_types[idx].unqual_cpp);
            hash = fnv1a_u32(hash, node.members[idx].offset);
        }

        std::string fields_decl{};
        std::string offset_checks{};
        for (std::size_t idx = 0u; idx < node.members.size(); ++idx) {
            const std::string m_name = node.members[idx].name.empty()
                ? ("field_" + std::to_string(idx))
                : node.members[idx].name;
            fields_decl += "    " + m_types[idx].unqual_cpp + " " + m_name + "{};\n";
            offset_checks += "static_assert(offsetof(" + cpp_name + ", " + m_name + ") == " +
                             std::to_string(node.members[idx].offset) + "u);\n";
        }

        std::string body = "struct " + cpp_name + " {\n"
                         + "    static constexpr std::uint32_t kScalarBytes = " + std::to_string(scalar_bytes) + "u;\n"
                         + "    static constexpr std::uint32_t kScalarAlign = " + std::to_string(scalar_align) + "u;\n"
                         + fields_decl + "};\n" + offset_checks;
        std::string code{};
        append_odr_block(code, "VKRT_SLANG_STRUCT_" + cpp_name, hash, body, "Slang struct " + cpp_name);
        if (!cpp_name.ends_with("_t")) code += "using " + cpp_name + "_t = " + cpp_name + ";\n";

        const auto existing_it = std::ranges::find_if(
            _emitted_structs, [&](const EmittedStruct& existing) { return existing.cpp_name == cpp_name; });
        if (existing_it != _emitted_structs.end()) {
            if (existing_it->layout_hash != hash) return false;
        } else {
            _emitted_structs.push_back({hash, cpp_name, std::move(code)});
        }

        out = {cpp_name, "vkrt::slang::" + cpp_name, base, base.empty() ? std::string{} : spec_suffix,
               scalar_bytes, scalar_align, cpp_sizeof, cpp_align, true};
        return true;
    }

    // Resolves push-constant parameters and opportunistic PhysicalStorageBuffer structs.
    [[nodiscard]] bool reflect_interface(std::string_view src_path, std::string_view entry_name,
                                         std::vector<KernelParam>& params, std::uint32_t& total_push_bytes) noexcept {
        if (_push_struct_id != 0u) {
            const SpvTypeNode& push_st = _types[_push_struct_id];
            params.reserve(push_st.members.size());
            for (std::size_t idx = 0u; idx < push_st.members.size(); ++idx) {
                const SpvMemberMeta& mem = push_st.members[idx];
                ResolvedType resolved{};
                if (!resolve_type(mem.type_id, resolved)) return false;
                if (!resolved.is_user_struct) {
                    std::fprintf(stderr,
                                 "spv_header_gen: Entry point %.*s (%.*s) param '%s' must be an explicit uniform struct\n",
                                 static_cast<int>(entry_name.size()), entry_name.data(),
                                 static_cast<int>(src_path.size()), src_path.data(),
                                 mem.name.c_str());
                    return false;
                }
                std::string p_name = sanitize_param_ident(mem.name, idx, params);
                params.push_back({std::move(resolved), mem.offset, std::move(p_name)});
            }
            if (!params.empty()) {
                total_push_bytes = params.back().offset + params.back().type.scalar_bytes;
                if (total_push_bytes > kMaxPushBytes) {
                    std::fprintf(stderr,
                                 "spv_header_gen: Entry point %.*s (%.*s) push constants (%u B) exceed kMaxPushBytes (%u B)\n",
                                 static_cast<int>(entry_name.size()), entry_name.data(),
                                 static_cast<int>(src_path.size()), src_path.data(),
                                 total_push_bytes, kMaxPushBytes);
                    return false;
                }
            }
        } else if (source_declares_uniform_params(src_path, entry_name)) {
            std::fprintf(stderr,
                         "spv_header_gen: Entry point %.*s (%.*s) declares uniform parameter(s) that were eliminated as unused\n",
                         static_cast<int>(entry_name.size()), entry_name.data(),
                         static_cast<int>(src_path.size()), src_path.data());
            return false;
        }

        for (std::size_t id = 1u; id < _types.size(); ++id) {
            const SpvTypeNode& ptr = _types[id];
            if (ptr.kind != SpvKind::Pointer || ptr.storage_class != kStoragePhysStorageBuffer) continue;
            if (ptr.elem_type >= _types.size() || _types[ptr.elem_type].kind != SpvKind::Struct) continue;
            if (_resolved_done[ptr.elem_type] || is_bf16_struct(ptr.elem_type)) continue;
            const std::string base = strip_slang_suffix(_names[ptr.elem_type]);
            if (!is_valid_cpp_ident(base) || base.starts_with("_Array_") || base == "DeviceView") continue;

            const std::size_t saved_emitted = _emitted_structs.size();
            const std::vector<bool> saved_done = _resolved_done;
            ResolvedType ignored{};
            if (!resolve_type(ptr.elem_type, ignored, /*silent=*/true)) {
                _emitted_structs.resize(saved_emitted);
                _resolved_done = saved_done;
            }
        }
        return true;
    }

    // Formats and writes the generated C++23 header file.
    [[nodiscard]] bool write_header(const char* hdr_path, std::span<const std::uint32_t> words,
                                    std::string_view src_path, std::string_view entry_name,
                                    std::string_view shader_name, std::string_view vn_ident,
                                    std::span<const KernelParam> params, std::uint32_t total_push_bytes) const noexcept {
        std::string out{};
        out.reserve(words.size() * 13u + 4096u);
        out += "// Auto-generated from ";
        out += src_path;
        out += " (";
        out += entry_name;
        out += ") via slangc + spv_header_gen (";
        out += std::to_string(words.size());
        out += " words)\n#pragma once\n\n#include <vkrt/slang_abi.hpp>\n\n#include <cstddef>\n#include <cstdint>\n";

        if (!_emitted_structs.empty()) {
            out += "\nnamespace vkrt::slang {\n";
            for (const EmittedStruct& st : _emitted_structs) {
                out += '\n';
                out += st.code;
            }
            out += "\n} // namespace vkrt::slang\n\n";
            for (const EmittedStruct& st : _emitted_structs) {
                if (!st.cpp_name.ends_with("_t")) {
                    out += "#ifndef VKRT_SLANG_ALIAS_" + st.cpp_name + "\n#define VKRT_SLANG_ALIAS_" + st.cpp_name +
                           "\nusing " + st.cpp_name + "_t = vkrt::slang::" + st.cpp_name + ";\n#endif\n";
                }
            }
        }

        out += "\ninline constexpr std::uint32_t ";
        out += vn_ident;
        out += '[';
        out += std::to_string(words.size());
        out += "] = {\n    ";
        std::array<char, 16> hex_buf{};
        for (std::size_t idx = 0u; idx < words.size(); ++idx) {
            const int written = std::snprintf(hex_buf.data(), hex_buf.size(), "0x%08xu,", words[idx]);
            out.append(hex_buf.data(), static_cast<std::size_t>(written));
            if ((idx + 1u) % kWordsPerOutputLine == 0u && idx + 1u < words.size()) out += "\n    ";
        }
        out += "\n};\n\n";

        const bool has_spv_prefix = vn_ident.starts_with("kSpv") && vn_ident.size() > 4u;
        const std::string vn_pascal{has_spv_prefix ? vn_ident.substr(4u) : vn_ident};
        const std::string kernel_ident = has_spv_prefix ? ("k" + vn_pascal) : (std::string{vn_ident} + "Spec");

        if (!params.empty()) {
            std::string entry_stem = to_pascal(entry_name);
            if (!is_valid_cpp_ident(entry_stem)) entry_stem = vn_pascal;
            for (const KernelParam& p : params) entry_stem += p.type.spec_suffix;
            const std::string args_type = entry_stem + "Args";

            std::string pack_args{};
            std::string tie_members{};
            std::string args_fields{};
            std::uint64_t args_hash = fnv1a_bytes(kFnvOffsetBasis64, args_type);
            for (std::size_t idx = 0u; idx < params.size(); ++idx) {
                if (idx > 0u) {
                    pack_args += ", ";
                    tie_members += ", ";
                }
                pack_args += params[idx].type.qual_cpp;
                tie_members += params[idx].name;
                args_fields += "    " + params[idx].type.qual_cpp + " " + params[idx].name + "{};\n";
                args_hash = fnv1a_bytes(fnv1a_bytes(args_hash, params[idx].name), params[idx].type.qual_cpp);
            }

            const std::string args_body = "struct " + args_type + " {\n" + args_fields +
                                          "    [[nodiscard]] constexpr auto tie() const noexcept { return std::tie(" +
                                          tie_members + "); }\n};\nusing " + args_type + "_t = " + args_type + ";\n";
            append_odr_block(out, "VKRT_SLANG_ARGS_" + args_type, args_hash, args_body, args_type);

            const std::string vn_args = vn_pascal + "Args";
            if (vn_args != args_type && is_valid_cpp_ident(vn_args)) {
                out += "#ifndef VKRT_SLANG_ARGS_" + vn_args + "\n#define VKRT_SLANG_ARGS_" + vn_args +
                       "\nusing " + vn_args + " = " + args_type + ";\nusing " + vn_args + "_t = " + args_type +
                       ";\n#endif\n";
            }
            out += "\ninline constexpr vkrt::Kernel<" + args_type + ", " + pack_args + "> ";
        } else {
            out += "inline constexpr vkrt::KernelSpec<> ";
        }

        out += kernel_ident + (params.empty() ? "{\n    " : "{{\n    ");
        out += vn_ident;
        out += ", \"";
        out += shader_name;
        out += "\", true, {" + std::to_string(_wg_size[0]) + "u, " + std::to_string(_wg_size[1]) + "u, " +
               std::to_string(_wg_size[2]) + (params.empty() ? "u}};\n" : "u}}};\n");

        out += "static_assert(decltype(" + kernel_ident + ")::kPushBytes == " + std::to_string(total_push_bytes) + "u);\n";
        for (std::size_t idx = 0u; idx < params.size(); ++idx) {
            out += "static_assert(decltype(" + kernel_ident + ")::kOffsets[" + std::to_string(idx) + "] == " +
                   std::to_string(params[idx].offset) + "u);\n";
        }

        UniqueFile hdr_file{std::fopen(hdr_path, "wb")};
        return hdr_file && std::fwrite(out.data(), 1u, out.size(), hdr_file.get()) == out.size();
    }
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 6 || argc > 7) {
        std::fprintf(stderr, "Usage: spv_header_gen <spv_in> <hdr_out> <vn_ident> <src_path> <entry_name> [specialize]\n");
        return 1;
    }

    const char* spv_path = argv[1];
    const char* hdr_path = argv[2];
    const std::string_view vn_ident = argv[3];
    const std::string_view src_path = argv[4];
    const std::string_view entry_name = argv[5];
    const std::string_view specialize_csv = (argc >= 7) ? std::string_view{argv[6]} : std::string_view{};

    std::string_view shader_name = hdr_path;
    if (const std::size_t slash = shader_name.find_last_of("/\\"); slash != std::string_view::npos) {
        shader_name = shader_name.substr(slash + 1u);
    }
    if (shader_name.ends_with(".hpp")) shader_name.remove_suffix(4u);

    std::vector<std::uint32_t> words{};
    if (!read_spv_words(spv_path, words)) {
        std::fprintf(stderr, "spv_header_gen: Failed to read SPIR-V binary '%s'\n", spv_path);
        return 1;
    }

    SpvReflector reflector{};
    if (!reflector.parse(words, entry_name, specialize_csv)) {
        std::fprintf(stderr, "spv_header_gen: Failed to parse SPIR-V reflection for '%s'\n", spv_path);
        return 1;
    }
    if (!reflector.check_no_function_spills(src_path, entry_name)) {
        return 1;
    }
    if (!reflector.emit_header(hdr_path, words, src_path, entry_name, shader_name, vn_ident)) {
        std::fprintf(stderr, "spv_header_gen: Failed to emit C++ header '%s'\n", hdr_path);
        return 1;
    }
    return 0;
}
