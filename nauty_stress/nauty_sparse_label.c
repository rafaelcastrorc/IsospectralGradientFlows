/* Read a simple undirected graph in CSR row order and print a canonical vertex order. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "nausparse.h"

static long peak_rss_kib(void)
{
    /* VmHWM measures this executable's memory after exec on Linux. */
    FILE *status = fopen("/proc/self/status", "r");
    if (!status) return -1;
    char line[256];
    long rss = -1;
    while (fgets(line, sizeof(line), status)) {
        if (sscanf(line, "VmHWM: %ld kB", &rss) == 1) break;
    }
    fclose(status);
    return rss;
}

int main(void)
{
    SG_DECL(input);
    SG_DECL(canonical);
    DEFAULTOPTIONS_SPARSEGRAPH(options);
    statsblk stats;
    int n;
    size_t arcs;

    if (scanf("%d %zu", &n, &arcs) != 2 || n < 2 || arcs % 2 != 0) {
        fputs("Expected a vertex count and an even arc count.\n", stderr);
        return EXIT_FAILURE;
    }
    SG_ALLOC(input, n, arcs, "input graph");
    input.nv = n;
    input.nde = arcs;
    size_t offset = 0;
    for (int i = 0; i < n; ++i) {
        int degree;
        if (scanf("%d", &degree) != 1 || degree < 0 || degree >= n ||
            (size_t)degree > arcs - offset) {
            fputs("Invalid degree in input graph.\n", stderr);
            return EXIT_FAILURE;
        }
        input.v[i] = offset;
        input.d[i] = degree;
        for (int j = 0; j < degree; ++j) {
            int neighbor;
            if (scanf("%d", &neighbor) != 1 || neighbor < 0 || neighbor >= n || neighbor == i) {
                fputs("Invalid neighbor in input graph.\n", stderr);
                return EXIT_FAILURE;
            }
            input.e[offset++] = neighbor;
        }
    }
    if (offset != arcs) {
        fputs("Input arc count does not match the header.\n", stderr);
        return EXIT_FAILURE;
    }

    int *lab = malloc((size_t)n * sizeof(*lab));
    int *ptn = malloc((size_t)n * sizeof(*ptn));
    int *orbits = malloc((size_t)n * sizeof(*orbits));
    if (!lab || !ptn || !orbits) {
        fputs("Could not allocate nauty's vertex arrays.\n", stderr);
        return EXIT_FAILURE;
    }
    nausparse_check(WORDSIZE, SETWORDSNEEDED(n), n, NAUTYVERSIONID);
    options.getcanon = TRUE;
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    sparsenauty(&input, lab, ptn, orbits, &options, &stats, &canonical);
    clock_gettime(CLOCK_MONOTONIC, &end);
    if (stats.errstatus != 0) {
        fprintf(stderr, "sparsenauty failed with status %d.\n", stats.errstatus);
        return EXIT_FAILURE;
    }

    double seconds = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;
    printf("%.9f %lu %ld\n", seconds, stats.numnodes, peak_rss_kib());
    for (int i = 0; i < n; ++i) {
        printf("%d%c", lab[i], i + 1 == n ? '\n' : ' ');
    }

    free(lab);
    free(ptn);
    free(orbits);
    SG_FREE(input);
    SG_FREE(canonical);
    return EXIT_SUCCESS;
}
