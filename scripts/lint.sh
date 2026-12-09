#!/bin/bash
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
#
# Runs the linters on our code. Their settings: pyproject.toml (ruff, codespell), .clang-tidy, .clang-format and
# .shellcheckrc. Checks only: nothing is rewritten unless --fix is given.
#
#   bash scripts/lint.sh [--format] [--fix] [--tidy BUILD_DIR]... [--only TOOLS]
#
#   - ruff: Python (errors, likely bugs, security, imports)
#   - ShellCheck: the shell scripts (warnings and errors)
#   - actionlint: the CI workflow
#   - codespell: spelling in code, comments and docs
#   - clang-tidy: C++, with a compile_commands.json. The CMake presets write one into build/cmake-<preset>/, so on
#     the headset run it after `cmake --preset frame-umetrack` (or pass --tidy <build dir>).
#   --format: also the formatters' checks: clang-format (C++), ruff format (Python), shfmt (shell). They report
#     what they would change; the code isn't formatted to them yet, so expect reports.
#   --fix: lets ruff apply its safe fixes (import order, unused imports)
#   --only: a comma-separated subset, e.g. --only ruff,shellcheck
#
# Tools come from PATH, or from $FHT_LINT_VENV: a Python venv with
#   pip install ruff shellcheck-py shfmt-py actionlint-py codespell clang-format clang-tidy
# A missing tool is skipped with a note. Exit status 1 when any tool reports something.
set -uo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root" || exit 2
format=0 fix=0 only=""
tidy_dirs=()
while (($#)); do
  case $1 in
    --format) format=1; shift ;;
    --fix) fix=1; shift ;;
    --tidy) tidy_dirs+=("${2:?--tidy needs a build folder}"); shift 2 ;;
    --only) only=${2:?--only needs a list}; shift 2 ;;
    -h|--help) sed -n "5,23p" "$0" | cut -c3-; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done

wanted() { [[ -z $only || ,$only, == *,$1,* ]]; }
tool() {
  if command -v "$1" > /dev/null 2>&1; then command -v "$1"; return; fi
  local d
  for d in bin Scripts; do
    for t in "${FHT_LINT_VENV:-/nonexistent}/$d/$1" "${FHT_LINT_VENV:-/nonexistent}/$d/$1.exe"; do
      if [[ -x $t ]]; then echo "$t"; return; fi
    done
  done
  return 1
}
python=$(command -v python3 || command -v python || true)
failed=()
step() { printf '\n== %s\n' "$1"; }
missing() { echo "skipped: $1 not found (PATH or \$FHT_LINT_VENV)"; }
result() {
  if (($2 == 0)); then echo "$1: clean"; else failed+=("$1"); fi
}
ours() {
  local f
  git ls-files -co --exclude-standard -- "$@" | grep -vE '(^|/)third_party/|^build/|^runtime/|^dist/' |
    while IFS= read -r f; do [[ -f $f ]] && printf '%s\n' "$f"; done
}

if wanted ruff; then
  step "ruff (Python)"
  if r=$(tool ruff); then
    if ((fix)); then "$r" check --fix .; else "$r" check --output-format concise .; fi
    result ruff $?
    if ((format)); then
      "$r" format --check . 2>&1 | tail -n 1
      ((PIPESTATUS[0] == 0)) || failed+=("ruff-format")
    fi
  else missing ruff; fi
fi

if wanted shellcheck; then
  step "shellcheck (shell scripts)"
  if s=$(tool shellcheck); then
    mapfile -t scripts < <(ours '*.sh')
    "$s" -x -S warning -f gcc "${scripts[@]}"
    result shellcheck $?
    if ((format)); then
      if f=$(tool shfmt); then
        n=$("$f" -i 2 -ci -bn -l "${scripts[@]}" | wc -l)
        echo "shfmt: $n of ${#scripts[@]} scripts would be reformatted (-i 2 -ci -bn)"
        ((n == 0)) || failed+=("shfmt")
      else missing shfmt; fi
    fi
  else missing shellcheck; fi
fi

if wanted actionlint; then
  step "actionlint (CI workflow)"
  if a=$(tool actionlint); then
    "$a" -no-color .github/workflows/*.yml
    result actionlint $?
  else missing actionlint; fi
fi

if wanted codespell; then
  step "codespell (spelling)"
  if c=$(tool codespell); then
    "$c" --toml pyproject.toml
    result codespell $?
  else missing codespell; fi
fi

cxx_files() {
  ours '*.cpp' '*.h' | grep -E '^(core|include|tests|backends/umetrack/(src|tests)|backends/mercury|hand-ray/src|panel)/' |
    grep -vE '^panel/assets/|_spv\.h$'
}

if ((format)) && wanted clang-format; then
  step "clang-format (C++ style)"
  if f=$(tool clang-format); then
    mapfile -t sources < <(cxx_files)
    n=0
    for file in "${sources[@]}"; do
      "$f" --dry-run -Werror "$file" > /dev/null 2>&1 || { echo "would reformat $file"; n=$((n + 1)); }
    done
    echo "clang-format: $n of ${#sources[@]} files would change"
    ((n == 0)) || failed+=("clang-format")
  else missing clang-format; fi
fi

if wanted clang-tidy; then
  step "clang-tidy (C++)"
  if ((${#tidy_dirs[@]} == 0)); then
    for d in build/cmake-*/ panel/build/; do [[ -f $d/compile_commands.json ]] && tidy_dirs+=("${d%/}"); done
  fi
  if ! t=$(tool clang-tidy); then
    missing clang-tidy
  elif ((${#tidy_dirs[@]} == 0)); then
    echo "skipped: no compile_commands.json (configure a CMake preset first, or pass --tidy <build dir>)"
  elif [[ -z $python ]]; then
    echo "skipped: clang-tidy needs python3 to read compile_commands.json"
  else
    status=0
    for d in "${tidy_dirs[@]}"; do
      echo "with $d/compile_commands.json"
      "$python" -c '
import json, os, sys
root = os.path.realpath(sys.argv[2])
ours = ("core/", "tests/", "backends/umetrack/src/", "backends/umetrack/tests/", "backends/mercury/", "hand-ray/src/",
        "panel/")
seen = set()
for e in json.load(open(sys.argv[1])):
    f = os.path.realpath(os.path.join(e["directory"], e["file"]))
    rel = os.path.relpath(f, root)
    if rel.startswith(ours) and "third_party" not in rel and f not in seen:
        seen.add(f)
        print(f)
' "$d/compile_commands.json" "$root" |
        xargs -r -P "$(nproc 2> /dev/null || echo 4)" -n 1 "$t" -p "$d" --quiet --config-file="$root/.clang-tidy" \
          > "$d/clang-tidy.log" 2>&1 || true
      n=$(grep -cE ' (warning|error): ' "$d/clang-tidy.log" || true)
      echo "clang-tidy: $n findings (full log: $d/clang-tidy.log)"
      grep -oE '\[[a-z0-9.,-]+\]$' "$d/clang-tidy.log" | sort | uniq -c | sort -rn | head -15
      ((n == 0)) || status=1
    done
    result clang-tidy "$status"
  fi
fi

echo
if ((${#failed[@]})); then
  echo "lint: findings from ${failed[*]}"
  exit 1
fi
echo "lint: all clean"
