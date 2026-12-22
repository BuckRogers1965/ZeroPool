#define _GNU_SOURCE
#include "zp_arena.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

int zp_arena_init(zp_arena_t *arena, int use_dma_heap) {
    memset(arena, 0, sizeof(*arena));
    arena->fd = -1;
    arena->size = ZP_ARENA_SIZE;

    if (!use_dma_heap) {
        if (posix_memalign((void **)&arena->base, 4096, arena->size) != 0) {
            fprintf(stderr, "[ARENA] posix_memalign failed\n");
            return -1;
        }
        memset(arena->base, 0, arena->size);
        arena->is_dma_heap = 0;
        return 0;
    }

    int heap_fd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (heap_fd < 0) {
        fprintf(stderr, "[ARENA] open(/dev/dma_heap/system) failed: %s\n", strerror(errno));
        return -1;
    }

    struct dma_heap_allocation_data alloc;
    memset(&alloc, 0, sizeof(alloc));
    alloc.len = arena->size;
    alloc.fd_flags = O_RDWR | O_CLOEXEC;

    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc) < 0) {
        fprintf(stderr, "[ARENA] DMA_HEAP_IOCTL_ALLOC failed: %s\n", strerror(errno));
        close(heap_fd);
        return -1;
    }
    close(heap_fd);

    void *ptr = mmap(NULL, arena->size, PROT_READ | PROT_WRITE, MAP_SHARED, alloc.fd, 0);
    if (ptr == MAP_FAILED) {
        fprintf(stderr, "[ARENA] mmap failed: %s\n", strerror(errno));
        close(alloc.fd);
        return -1;
    }

    arena->fd = (int)alloc.fd;
    arena->base = (uint8_t *)ptr;
    arena->is_dma_heap = 1;
    return 0;
}

void zp_arena_destroy(zp_arena_t *arena) {
    if (!arena || !arena->base) return;
    if (arena->is_dma_heap) {
        munmap(arena->base, arena->size);
        if (arena->fd >= 0) close(arena->fd);
    } else {
        free(arena->base);
    }
    arena->base = NULL;
    arena->fd = -1;
    arena->is_dma_heap = 0;
}

void zp_arena_sync_start(const zp_arena_t *arena, int is_write) {
    if (!arena || !arena->is_dma_heap || arena->fd < 0) return;
    struct dma_buf_sync s = {
        .flags = DMA_BUF_SYNC_START | (is_write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ)
    };
    (void)ioctl(arena->fd, DMA_BUF_IOCTL_SYNC, &s);
}

void zp_arena_sync_end(const zp_arena_t *arena, int is_write) {
    if (!arena || !arena->is_dma_heap || arena->fd < 0) return;
    struct dma_buf_sync s = {
        .flags = DMA_BUF_SYNC_END | (is_write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ)
    };
    (void)ioctl(arena->fd, DMA_BUF_IOCTL_SYNC, &s);
}
