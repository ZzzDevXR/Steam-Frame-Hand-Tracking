// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include "json.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace fht::json {

namespace {

const Value kNull;
const std::string kEmpty;

struct Parser {
  std::string_view s;
  size_t i = 0;
  std::string error;
  int depth = 0;

  bool fail(const char* what) {
    if (error.empty()) error = std::string(what) + " at byte " + std::to_string(i);
    return false;
  }
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }
  bool literal(const char* word, Value v, Value& out) {
    size_t n = std::strlen(word);
    if (s.compare(i, n, word) != 0) return fail("unexpected token");
    i += n;
    out = std::move(v);
    return true;
  }
  static void utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out += char(cp);
    } else if (cp < 0x800) {
      out += char(0xC0 | (cp >> 6));
      out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += char(0xE0 | (cp >> 12));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    } else {
      out += char(0xF0 | (cp >> 18));
      out += char(0x80 | ((cp >> 12) & 0x3F));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    }
  }
  bool hex4(uint32_t& v) {
    if (i + 4 > s.size()) return fail("short \\u escape");
    v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = s[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
      else return fail("bad \\u escape");
    }
    return true;
  }
  bool string(std::string& out) {
    ++i;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return fail("control character in string");
      if (c != '\\') {
        out += c;
        continue;
      }
      if (i >= s.size()) break;
      char e = s[i++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          uint32_t cp;
          if (!hex4(cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
            i += 2;
            uint32_t lo;
            if (!hex4(lo)) return false;
            if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          utf8(out, cp);
          break;
        }
        default: return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }
  bool number(Value& out) {
    size_t start = i;
    if (s[i] == '-') ++i;
    while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' || s[i] == 'e' || s[i] == 'E' ||
                            s[i] == '+' || s[i] == '-'))
      ++i;
    std::string text(s.substr(start, i - start));
    char* end = nullptr;
    errno = 0;
    double d = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || text.empty()) return fail("bad number");
    out = Value(d);
    return true;
  }
  bool value(Value& out) {
    if (++depth > 256) return fail("nesting too deep");
    ws();
    if (i >= s.size()) return fail("unexpected end");
    char c = s[i];
    bool ok;
    if (c == '{') {
      ok = object(out);
    } else if (c == '[') {
      ok = array(out);
    } else if (c == '"') {
      std::string str;
      ok = string(str);
      if (ok) out = Value(std::move(str));
    } else if (c == 't') {
      ok = literal("true", Value(true), out);
    } else if (c == 'f') {
      ok = literal("false", Value(false), out);
    } else if (c == 'n') {
      ok = literal("null", Value(), out);
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      ok = number(out);
    } else {
      ok = fail("unexpected character");
    }
    --depth;
    return ok;
  }
  bool array(Value& out) {
    ++i;
    out = Value::array();
    ws();
    if (i < s.size() && s[i] == ']') {
      ++i;
      return true;
    }
    for (;;) {
      Value item;
      if (!value(item)) return false;
      out.push(std::move(item));
      ws();
      if (i >= s.size()) return fail("unterminated array");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == ']') {
        ++i;
        return true;
      }
      return fail("expected , or ]");
    }
  }
  bool object(Value& out) {
    ++i;
    out = Value::object();
    ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return true;
    }
    for (;;) {
      ws();
      if (i >= s.size() || s[i] != '"') return fail("expected a key");
      std::string key;
      if (!string(key)) return false;
      ws();
      if (i >= s.size() || s[i] != ':') return fail("expected :");
      ++i;
      Value item;
      if (!value(item)) return false;
      out.set(std::move(key), std::move(item));
      ws();
      if (i >= s.size()) return fail("unterminated object");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == '}') {
        ++i;
        return true;
      }
      return fail("expected , or }");
    }
  }
};

void newline(std::string& out, int indent, int depth) {
  if (indent < 0) return;
  out += '\n';
  out.append(size_t(indent * depth), ' ');
}

}

std::string quote(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out += '"';
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", unsigned(static_cast<unsigned char>(c)));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  out += '"';
  return out;
}

Value Value::parse(std::string_view text, std::string* error) {
  Parser p;
  p.s = text;
  Value out;
  bool ok = p.value(out);
  if (ok) {
    p.ws();
    if (p.i != text.size()) ok = p.fail("trailing characters");
  }
  if (!ok) {
    if (error) *error = p.error;
    return Value();
  }
  return out;
}

const std::string& Value::as_string() const { return is_string() ? string_ : kEmpty; }

const Value& Value::operator[](size_t index) const {
  return is_array() && index < array_.size() ? array_[index] : kNull;
}

Value& Value::push(Value v) {
  if (!is_array()) *this = array();
  array_.push_back(std::move(v));
  return array_.back();
}

const Value& Value::operator[](std::string_view key) const {
  if (!is_object()) return kNull;
  for (const auto& [k, v] : object_)
    if (k == key) return v;
  return kNull;
}

bool Value::has(std::string_view key) const {
  if (!is_object()) return false;
  for (const auto& kv : object_)
    if (kv.first == key) return true;
  return false;
}

Value& Value::set(std::string key, Value v) {
  if (!is_object()) *this = object();
  for (auto& kv : object_)
    if (kv.first == key) {
      kv.second = std::move(v);
      return kv.second;
    }
  object_.emplace_back(std::move(key), std::move(v));
  return object_.back().second;
}

void Value::dump_to(std::string& out, int indent, int depth) const {
  switch (type_) {
    case Type::Null: out += "null"; break;
    case Type::Bool: out += bool_ ? "true" : "false"; break;
    case Type::Number: {
      if (!std::isfinite(number_)) {
        out += "null";
      } else if (number_ == std::floor(number_) && std::fabs(number_) < 9.007199254740992e15) {
        out += std::to_string(int64_t(number_));
      } else {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.17g", number_);
        out += buf;
      }
      break;
    }
    case Type::String: out += quote(string_); break;
    case Type::Array: {
      out += '[';
      for (size_t k = 0; k < array_.size(); ++k) {
        if (k) out += ',';
        newline(out, indent, depth + 1);
        array_[k].dump_to(out, indent, depth + 1);
      }
      if (!array_.empty()) newline(out, indent, depth);
      out += ']';
      break;
    }
    case Type::Object: {
      out += '{';
      for (size_t k = 0; k < object_.size(); ++k) {
        if (k) out += ',';
        newline(out, indent, depth + 1);
        out += quote(object_[k].first);
        out += indent < 0 ? ":" : ": ";
        object_[k].second.dump_to(out, indent, depth + 1);
      }
      if (!object_.empty()) newline(out, indent, depth);
      out += '}';
      break;
    }
  }
}

std::string Value::dump(int indent) const {
  std::string out;
  dump_to(out, indent, 0);
  return out;
}

bool parse_file(const std::string& path, Value& out, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error) *error = path + ": cannot open";
    return false;
  }
  std::stringstream buf;
  buf << in.rdbuf();
  std::string text = buf.str();
  std::string e;
  out = Value::parse(text, &e);
  if (!e.empty()) {
    if (error) *error = path + ": " + e;
    return false;
  }
  return true;
}

bool write_file(const std::string& path, const Value& value, int indent, std::string* error) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      if (error) *error = tmp + ": cannot create";
      return false;
    }
    out << value.dump(indent) << '\n';
    out.flush();
    if (!out.good()) {
      if (error) *error = tmp + ": write failed";
      return false;
    }
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    if (error) *error = path + ": rename failed: " + std::strerror(errno);
    return false;
  }
  return true;
}

}
