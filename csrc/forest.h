#ifndef FOREST_H
#define FOREST_H

/* In-memory forest parsed from the serialization YAML
 * (see ../notes/foest_serialization.md). Indices, not names, drive the worker. */

typedef struct FNode {
    int feature;        /* -1 for a leaf, else the feature index of the test */
    int threshold;      /* threshold index (internal node) */
    int label;          /* label index (leaf) */
    struct FNode *low;  /* test true  (feature <= threshold) */
    struct FNode *high; /* test false (feature >  threshold) */
} FNode;

typedef struct {
    char *name;
    int n_thresholds;
    double *thresholds; /* sorted ascending */
    int n_cells;        /* n_thresholds + 1 */
} Feature;

typedef struct {
    int n_features;
    Feature *features;
    int n_labels;
    char **labels;
    int n_trees;
    FNode **trees;
} Forest;

Forest *forest_load_file(const char *path);
Forest *forest_load_string(const char *text);   /* parse from a YAML string (from the broker) */
void forest_free(Forest *f);
void forest_summary(const Forest *f);

/* Hard-majority vote on a cell vector (one cell index per feature, in feature
 * order). Walks each tree (cells[feature] <= threshold -> low, else high),
 * tallies the leaf labels, and returns the argmax (first max on ties). */
int forest_vote(const Forest *f, const int *cells);

#endif /* FOREST_H */
