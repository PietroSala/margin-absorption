# Standalone build for the margin-absorption size experiment.
# Needs CUDD 3.0.0 and libyaml 0.2.5 built as static libraries. Run ./setup_deps.sh to
# download and build them into ./cudd-3.0.0 and ./yaml-0.2.5, or point CUDD/YAML at
# existing builds:  make CUDD=/path/to/cudd-3.0.0 YAML=/path/to/yaml-0.2.5

CUDD ?= ./cudd-3.0.0
YAML ?= ./yaml-0.2.5

CC = cc
CFLAGS = -O2 -std=c99 -Wall -fPIC -DHAVE_IEEE_754 -DBSD -DSIZEOF_LONG=8 -DSIZEOF_VOID_P=8 \
  -I$(CUDD) -I$(CUDD)/cudd -I$(CUDD)/mtr -I$(CUDD)/epd -I$(CUDD)/st -I$(CUDD)/util \
  -I$(YAML)/include -Icsrc

LIBS = $(CUDD)/cudd/.libs/libcudd.a $(YAML)/src/.libs/libyaml.a -lm

SRC = csrc/bench.c csrc/forest.c csrc/encode.c csrc/margin.c csrc/absorb_bench.c

bench: $(SRC) csrc/absorb_bench.h
	$(CC) $(CFLAGS) -o bench $(SRC) $(LIBS)

clean:
	rm -f bench

.PHONY: clean
