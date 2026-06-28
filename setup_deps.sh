#!/usr/bin/env bash
# Download and build the two C dependencies as static libraries, into ./cudd-3.0.0 and
# ./yaml-0.2.5, where the Makefile expects them. Re-running is a no-op once built.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"

if [ ! -f cudd-3.0.0/cudd/.libs/libcudd.a ]; then
  echo ">> CUDD 3.0.0"
  curl -L https://github.com/ivmai/cudd/archive/refs/tags/cudd-3.0.0.tar.gz -o cudd.tgz
  tar xzf cudd.tgz && rm -f cudd.tgz
  rm -rf cudd-3.0.0 && mv cudd-cudd-3.0.0 cudd-3.0.0
  ( cd cudd-3.0.0 && ./configure CFLAGS="-O2 -fPIC" && make -j )
fi

if [ ! -f yaml-0.2.5/src/.libs/libyaml.a ]; then
  echo ">> libyaml 0.2.5"
  curl -L https://github.com/yaml/libyaml/releases/download/0.2.5/yaml-0.2.5.tar.gz -o yaml.tgz
  tar xzf yaml.tgz && rm -f yaml.tgz
  ( cd yaml-0.2.5 && ./configure CFLAGS="-O2 -fPIC" && make -j )
fi

echo ">> dependencies ready; now run: make"
