// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fht::json {

class Value {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Value() = default;
  Value(std::nullptr_t) {}
  Value(bool b) : type_(Type::Bool), bool_(b) {}
  Value(double d) : type_(Type::Number), number_(d) {}
  Value(int v) : type_(Type::Number), number_(v) {}
  Value(int64_t v) : type_(Type::Number), number_(double(v)) {}
  Value(uint64_t v) : type_(Type::Number), number_(double(v)) {}
  Value(const char* s) : type_(Type::String), string_(s) {}
  Value(std::string s) : type_(Type::String), string_(std::move(s)) {}
  static Value array() { Value v; v.type_ = Type::Array; return v; }
  static Value object() { Value v; v.type_ = Type::Object; return v; }

  static Value parse(std::string_view text, std::string* error = nullptr);
  std::string dump(int indent = -1) const;

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_bool() const { return type_ == Type::Bool; }
  bool is_number() const { return type_ == Type::Number; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }

  bool as_bool(bool fallback = false) const { return is_bool() ? bool_ : fallback; }
  double as_number(double fallback = 0) const { return is_number() ? number_ : fallback; }
  int64_t as_int(int64_t fallback = 0) const { return is_number() ? int64_t(number_) : fallback; }
  const std::string& as_string() const;
  std::string string_or(const std::string& fallback) const { return is_string() ? string_ : fallback; }

  size_t size() const { return is_array() ? array_.size() : is_object() ? object_.size() : 0; }
  const Value& operator[](size_t index) const;
  const Value& operator[](int index) const { return index < 0 ? (*this)[size_t(-1)] : (*this)[size_t(index)]; }
  const std::vector<Value>& items() const { return array_; }
  Value& push(Value v);

  const Value& operator[](std::string_view key) const;
  const Value& operator[](const char* key) const { return (*this)[std::string_view(key)]; }
  bool has(std::string_view key) const;
  const std::vector<std::pair<std::string, Value>>& members() const { return object_; }
  Value& set(std::string key, Value v);

 private:
  void dump_to(std::string& out, int indent, int depth) const;

  Type type_ = Type::Null;
  bool bool_ = false;
  double number_ = 0;
  std::string string_;
  std::vector<Value> array_;
  std::vector<std::pair<std::string, Value>> object_;
};

bool parse_file(const std::string& path, Value& out, std::string* error);
bool write_file(const std::string& path, const Value& value, int indent, std::string* error);
std::string quote(std::string_view s);

}
