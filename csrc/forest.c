/* Load a forest from the serialization YAML using libyaml's document API. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <yaml.h>

#include "forest.h"

/* Value node for `key` in a mapping node, or NULL. */
static yaml_node_t *map_get(yaml_document_t *doc, yaml_node_t *map, const char *key) {
    if (!map || map->type != YAML_MAPPING_NODE) return NULL;
    for (yaml_node_pair_t *p = map->data.mapping.pairs.start;
         p < map->data.mapping.pairs.top; p++) {
        yaml_node_t *k = yaml_document_get_node(doc, p->key);
        if (k && k->type == YAML_SCALAR_NODE &&
            strcmp((char *)k->data.scalar.value, key) == 0)
            return yaml_document_get_node(doc, p->value);
    }
    return NULL;
}

static const char *scalar(yaml_node_t *n) {
    return (n && n->type == YAML_SCALAR_NODE) ? (const char *)n->data.scalar.value : NULL;
}

static FNode *parse_node(yaml_document_t *doc, yaml_node_t *n) {
    FNode *node = calloc(1, sizeof(FNode));
    node->feature = -1;
    yaml_node_t *lab = map_get(doc, n, "label");
    if (lab) {                              /* leaf */
        node->label = atoi(scalar(lab));
        return node;
    }
    yaml_node_t *test = map_get(doc, n, "test");  /* internal */
    node->feature = atoi(scalar(map_get(doc, test, "feature")));
    node->threshold = atoi(scalar(map_get(doc, test, "threshold")));
    node->low = parse_node(doc, map_get(doc, n, "low"));
    node->high = parse_node(doc, map_get(doc, n, "high"));
    return node;
}

static void free_node(FNode *n) {
    if (!n) return;
    free_node(n->low);
    free_node(n->high);
    free(n);
}

static Forest *forest_from_doc(yaml_document_t *doc) {
    yaml_node_t *root = yaml_document_get_root_node(doc);
    if (!root || root->type != YAML_MAPPING_NODE) return NULL;

    Forest *f = calloc(1, sizeof(Forest));

    /* features */
    yaml_node_t *feats = map_get(doc, root, "features");
    if (feats && feats->type == YAML_MAPPING_NODE) {
        int nf = (int)(feats->data.mapping.pairs.top - feats->data.mapping.pairs.start);
        f->n_features = nf;
        f->features = calloc(nf, sizeof(Feature));
        int i = 0;
        for (yaml_node_pair_t *p = feats->data.mapping.pairs.start;
             p < feats->data.mapping.pairs.top; p++, i++) {
            yaml_node_t *k = yaml_document_get_node(doc, p->key);
            yaml_node_t *v = yaml_document_get_node(doc, p->value);
            f->features[i].name = strdup(scalar(k) ? scalar(k) : "");
            int nt = (v && v->type == YAML_SEQUENCE_NODE)
                ? (int)(v->data.sequence.items.top - v->data.sequence.items.start) : 0;
            f->features[i].n_thresholds = nt;
            f->features[i].n_cells = nt + 1;
            f->features[i].thresholds = calloc(nt, sizeof(double));
            for (int j = 0; j < nt; j++)
                f->features[i].thresholds[j] =
                    atof(scalar(yaml_document_get_node(doc, v->data.sequence.items.start[j])));
        }
    }

    /* labels */
    yaml_node_t *labs = map_get(doc, root, "labels");
    if (labs && labs->type == YAML_SEQUENCE_NODE) {
        int nl = (int)(labs->data.sequence.items.top - labs->data.sequence.items.start);
        f->n_labels = nl;
        f->labels = calloc(nl, sizeof(char *));
        for (int j = 0; j < nl; j++) {
            const char *s = scalar(yaml_document_get_node(doc, labs->data.sequence.items.start[j]));
            f->labels[j] = strdup(s ? s : "");
        }
    }

    /* trees: every root pair whose key is neither "features" nor "labels" */
    int cap = 8;
    f->trees = calloc(cap, sizeof(FNode *));
    f->n_trees = 0;
    for (yaml_node_pair_t *p = root->data.mapping.pairs.start;
         p < root->data.mapping.pairs.top; p++) {
        yaml_node_t *k = yaml_document_get_node(doc, p->key);
        const char *key = scalar(k);
        if (!key || strcmp(key, "features") == 0 || strcmp(key, "labels") == 0) continue;
        if (f->n_trees == cap) { cap *= 2; f->trees = realloc(f->trees, cap * sizeof(FNode *)); }
        f->trees[f->n_trees++] = parse_node(doc, yaml_document_get_node(doc, p->value));
    }
    return f;
}

Forest *forest_load_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "forest: cannot open %s\n", path); return NULL; }
    yaml_parser_t parser;
    yaml_document_t doc;
    if (!yaml_parser_initialize(&parser)) { fclose(fp); return NULL; }
    yaml_parser_set_input_file(&parser, fp);
    if (!yaml_parser_load(&parser, &doc)) {
        fprintf(stderr, "forest: YAML parse error\n");
        yaml_parser_delete(&parser); fclose(fp); return NULL;
    }
    Forest *f = forest_from_doc(&doc);
    yaml_document_delete(&doc);
    yaml_parser_delete(&parser);
    fclose(fp);
    return f;
}

Forest *forest_load_string(const char *text) {
    yaml_parser_t parser;
    yaml_document_t doc;
    if (!yaml_parser_initialize(&parser)) return NULL;
    yaml_parser_set_input_string(&parser, (const unsigned char *)text, strlen(text));
    if (!yaml_parser_load(&parser, &doc)) {
        fprintf(stderr, "forest: YAML parse error\n");
        yaml_parser_delete(&parser); return NULL;
    }
    Forest *f = forest_from_doc(&doc);
    yaml_document_delete(&doc);
    yaml_parser_delete(&parser);
    return f;
}

void forest_free(Forest *f) {
    if (!f) return;
    for (int i = 0; i < f->n_features; i++) { free(f->features[i].name); free(f->features[i].thresholds); }
    free(f->features);
    for (int i = 0; i < f->n_labels; i++) free(f->labels[i]);
    free(f->labels);
    for (int i = 0; i < f->n_trees; i++) free_node(f->trees[i]);
    free(f->trees);
    free(f);
}

int forest_vote(const Forest *f, const int *cells) {
    int *tally = calloc(f->n_labels, sizeof(int));
    for (int t = 0; t < f->n_trees; t++) {
        const FNode *n = f->trees[t];
        while (n->feature >= 0)
            n = (cells[n->feature] <= n->threshold) ? n->low : n->high;
        tally[n->label]++;
    }
    int best = 0;
    for (int l = 1; l < f->n_labels; l++)
        if (tally[l] > tally[best]) best = l;   /* strict: first max wins ties */
    free(tally);
    return best;
}

static void count_nodes(const FNode *n, long *internal, long *leaves) {
    if (!n) return;
    if (n->feature < 0) { (*leaves)++; return; }
    (*internal)++;
    count_nodes(n->low, internal, leaves);
    count_nodes(n->high, internal, leaves);
}

void forest_summary(const Forest *f) {
    printf("features (%d):", f->n_features);
    for (int i = 0; i < f->n_features; i++)
        printf(" %s=%d(cells %d)", f->features[i].name, f->features[i].n_thresholds,
               f->features[i].n_cells);
    printf("\nlabels (%d):", f->n_labels);
    for (int i = 0; i < f->n_labels; i++) printf(" %s", f->labels[i]);
    long internal = 0, leaves = 0;
    for (int i = 0; i < f->n_trees; i++) count_nodes(f->trees[i], &internal, &leaves);
    printf("\ntrees: %d\ntotal internal nodes: %ld | total leaves: %ld\n",
           f->n_trees, internal, leaves);
}
