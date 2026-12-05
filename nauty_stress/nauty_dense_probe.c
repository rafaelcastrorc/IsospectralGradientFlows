/* Measure uncolored dense canonical labeling with pynauty's search settings. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "nauty.h"

static unsigned long nodes;
static unsigned long node_limit;

static void count_node(graph *g, int *lab, int *ptn, int level, int cells,
                       int target, int code, int m, int n)
{
    (void)g; (void)lab; (void)ptn; (void)level; (void)cells;
    (void)target; (void)code; (void)m; (void)n;
    if (++nodes >= node_limit) nauty_kill_request = 1;
}

int main(void)
{
    int n, edges;
    if (scanf("%d %d %lu", &n, &edges, &node_limit) != 3 ||
        n < 1 || edges < 0 || node_limit == 0) {
        fputs("Expected a vertex count, edge count, and positive node limit.\n", stderr);
        return EXIT_FAILURE;
    }

    int m = SETWORDSNEEDED(n);
    int worksize = 66 * m;
    graph *input = calloc((size_t)m * n, sizeof(*input));
    graph *canonical = calloc((size_t)m * n, sizeof(*canonical));
    setword *workspace = calloc(worksize, sizeof(*workspace));
    int *lab = calloc(n, sizeof(*lab));
    int *ptn = calloc(n, sizeof(*ptn));
    int *orbits = calloc(n, sizeof(*orbits));
    if (!input || !canonical || !workspace || !lab || !ptn || !orbits) {
        fputs("Could not allocate dense graph buffers.\n", stderr);
        return EXIT_FAILURE;
    }
    for (int i = 0; i < edges; ++i) {
        int u, v;
        if (scanf("%d %d", &u, &v) != 2 || u < 0 || v >= n || u >= v) {
            fputs("Expected each edge as u v with 0 <= u < v < n.\n", stderr);
            return EXIT_FAILURE;
        }
        ADDONEEDGE(input, u, v, m);
    }

    DEFAULTOPTIONS_GRAPH(options);
    statsblk stats;
    options.getcanon = TRUE;
    options.cartesian = TRUE;
    options.linelength = 0;
    options.usernodeproc = count_node;
    nauty_check(WORDSIZE, m, n, NAUTYVERSIONID);
    clock_t start = clock();
    nauty(input, lab, ptn, NULL, orbits, &options, &stats, workspace, worksize,
          m, n, canonical);
    double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
    if (stats.errstatus != 0 && stats.errstatus != NAUKILLED) {
        fprintf(stderr, "Dense nauty failed with status %d.\n", stats.errstatus);
        return EXIT_FAILURE;
    }
    printf("%s %lu %.9f\n", stats.errstatus == NAUKILLED ? "node_limit" : "completed",
           stats.numnodes, seconds);
    if (stats.errstatus == 0) {
        for (int i = 0; i < n; ++i) printf("%d%c", lab[i], i == n - 1 ? '\n' : ' ');
    }

    free(input);
    free(canonical);
    free(workspace);
    free(lab);
    free(ptn);
    free(orbits);
    return EXIT_SUCCESS;
}
