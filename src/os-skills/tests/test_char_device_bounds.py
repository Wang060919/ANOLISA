"""Regression tests for bounds and copy-fault handling in char_device.c."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CHAR_DEVICE_C = (
    Path(__file__).resolve().parents[1]
    / "devops"
    / "kernel-dev"
    / "examples"
    / "char_device"
    / "char_device.c"
)

STUB_HEADERS = {
    "linux/init.h": r"""
#ifndef _STUB_INIT_H
#define _STUB_INIT_H
#define __init
#define __exit
#endif
""".lstrip(),
    "linux/module.h": r"""
#ifndef _STUB_MODULE_H
#define _STUB_MODULE_H
#define THIS_MODULE ((struct module *)0)
#define MODULE_LICENSE(x)
#define MODULE_AUTHOR(x)
#define MODULE_DESCRIPTION(x)
#define MODULE_VERSION(x)
#define module_init(fn) \
    static int (*const _stub_init_##fn)(void) __attribute__((unused)) = (fn)
#define module_exit(fn) \
    static void (*const _stub_exit_##fn)(void) __attribute__((unused)) = (fn)
struct module { int dummy; };
#endif
""".lstrip(),
    "linux/kernel.h": r"""
#ifndef _STUB_KERNEL_H
#define _STUB_KERNEL_H
#include <stddef.h>
#include <sys/types.h>
#define KERN_INFO ""
#define KERN_ERR ""
#define MAJOR(dev) ((int)((dev) >> 20))
#define MINOR(dev) ((int)((dev) & ((1U << 20) - 1)))
#define IS_ERR(ptr) ((unsigned long)(ptr) >= (unsigned long)-4095)
#define PTR_ERR(ptr) ((long)(ptr))
static inline int printk(const char *fmt, ...) { (void)fmt; return 0; }
#endif
""".lstrip(),
    "linux/errno.h": r"""
#ifndef _STUB_ERRNO_H
#define _STUB_ERRNO_H
#define EFAULT 14
#define EINVAL 22
#define ERESTARTSYS 512
#endif
""".lstrip(),
    "linux/mutex.h": r"""
#ifndef _STUB_MUTEX_H
#define _STUB_MUTEX_H
#include <pthread.h>
struct mutex {
    pthread_mutex_t lock;
};
#define DEFINE_MUTEX(mutexname) \
    struct mutex mutexname = { .lock = PTHREAD_MUTEX_INITIALIZER }
static int stub_mutex_interrupt_next = 0;
static inline void mutex_init(struct mutex *lock) {
    pthread_mutex_init(&lock->lock, NULL);
}
static inline void mutex_destroy(struct mutex *lock) {
    pthread_mutex_destroy(&lock->lock);
}
static inline void mutex_lock(struct mutex *lock) {
    pthread_mutex_lock(&lock->lock);
}
static inline int mutex_lock_interruptible(struct mutex *lock) {
    if (__atomic_exchange_n(&stub_mutex_interrupt_next, 0, __ATOMIC_SEQ_CST)) {
        return -4; /* -EINTR */
    }
    return pthread_mutex_lock(&lock->lock) == 0 ? 0 : -4;
}
static inline void mutex_unlock(struct mutex *lock) {
    pthread_mutex_unlock(&lock->lock);
}
#endif
""".lstrip(),
    "linux/string.h": r"""
#ifndef _STUB_STRING_H
#define _STUB_STRING_H
#include <string.h>
#endif
""".lstrip(),
    "linux/fs.h": r"""
#ifndef _STUB_FS_H
#define _STUB_FS_H
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#ifndef __user
#define __user
#endif
#if !defined(__linux__)
typedef long long loff_t;
#endif
struct inode { int dummy; };
struct file { int dummy; };
struct module;
struct file_operations {
    struct module *owner;
    int (*open)(struct inode *, struct file *);
    int (*release)(struct inode *, struct file *);
    ssize_t (*read)(struct file *, char __user *, size_t, loff_t *);
    ssize_t (*write)(struct file *, const char __user *, size_t, loff_t *);
};
static inline int alloc_chrdev_region(dev_t *dev, unsigned baseminor, unsigned count, const char *name) {
    (void)baseminor; (void)count; (void)name;
    *dev = 0;
    return 0;
}
static inline void unregister_chrdev_region(dev_t from, unsigned count) {
    (void)from; (void)count;
}
#endif
""".lstrip(),
    "linux/cdev.h": r"""
#ifndef _STUB_CDEV_H
#define _STUB_CDEV_H
#include <linux/fs.h>
struct cdev {
    struct module *owner;
    const struct file_operations *ops;
};
static inline void cdev_init(struct cdev *cdev, const struct file_operations *fops) {
    cdev->ops = fops;
}
static inline int cdev_add(struct cdev *p, dev_t dev, unsigned count) {
    (void)p; (void)dev; (void)count;
    return 0;
}
static inline void cdev_del(struct cdev *p) { (void)p; }
#endif
""".lstrip(),
    "linux/device.h": r"""
#ifndef _STUB_DEVICE_H
#define _STUB_DEVICE_H
#include <linux/fs.h>
struct class { int dummy; };
struct device { int dummy; };
static inline struct class *class_create(const char *name) {
    static struct class cls;
    (void)name;
    return &cls;
}
static inline void class_destroy(struct class *cls) { (void)cls; }
static inline struct device *device_create(
    struct class *cls, struct device *parent, dev_t devt, void *drvdata, const char *fmt, ...
) {
    static struct device dev;
    (void)cls; (void)parent; (void)devt; (void)drvdata; (void)fmt;
    return &dev;
}
static inline void device_destroy(struct class *cls, dev_t devt) {
    (void)cls; (void)devt;
}
#endif
""".lstrip(),
    "linux/uaccess.h": r"""
#ifndef _STUB_UACCESS_H
#define _STUB_UACCESS_H
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int stub_copy_to_calls = 0;
static int stub_copy_from_calls = 0;
static unsigned long stub_last_to_n = 0;
static unsigned long stub_last_from_n = 0;
static int stub_copy_to_fault_mode = 0;   /* 0=ok, 1=full fault, 2=partial fault */
static int stub_copy_from_fault_mode = 0; /* 0=ok, 1=full fault, 2=partial fault */

static inline unsigned long copy_to_user(void *to, const void *from, unsigned long n) {
    __atomic_fetch_add(&stub_copy_to_calls, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&stub_last_to_n, n, __ATOMIC_RELAXED);
    if (n > 256UL) {
        fprintf(stderr, "copy_to_user called with out-of-bounds length: %lu\n", n);
        exit(10);
    }
    int fault_mode = __atomic_load_n(&stub_copy_to_fault_mode, __ATOMIC_RELAXED);
    if (fault_mode == 1) {
        return n;
    }
    if (fault_mode == 2) {
        unsigned long copied = n > 1UL ? n / 2UL : 0UL;
        if (copied > 0UL) {
            memcpy(to, from, copied);
        }
        return n - copied;
    }
    memcpy(to, from, n);
    return 0;
}

static inline unsigned long copy_from_user(void *to, const void *from, unsigned long n) {
    __atomic_fetch_add(&stub_copy_from_calls, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&stub_last_from_n, n, __ATOMIC_RELAXED);
    if (n > 256UL) {
        fprintf(stderr, "copy_from_user called with out-of-bounds length: %lu\n", n);
        exit(11);
    }
    int fault_mode = __atomic_load_n(&stub_copy_from_fault_mode, __ATOMIC_RELAXED);
    if (fault_mode == 1) {
        return n;
    }
    if (fault_mode == 2) {
        /* Simulate a partial copy that writes into `to` before faulting. */
        unsigned long copied = n > 1UL ? n / 2UL : 0UL;
        if (copied > 0UL) {
            memcpy(to, from, copied);
        }
        return n - copied;
    }
    memcpy(to, from, n);
    return 0;
}
#endif
""".lstrip(),
}

HARNESS_TEMPLATE = r"""
#define _GNU_SOURCE
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "{char_device_c}"

#define CHECK(cond, msg) \
    do {{ \
        if (!(cond)) {{ \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg)); \
            return 1; \
        }} \
    }} while (0)

static void reset_stub_counters(void) {{
    stub_copy_to_calls = 0;
    stub_copy_from_calls = 0;
    stub_last_to_n = 0;
    stub_last_from_n = 0;
    stub_copy_to_fault_mode = 0;
    stub_copy_from_fault_mode = 0;
}}

int main(void) {{
    char out[BUFFER_SIZE + 16];
    char payload[BUFFER_SIZE + 64];
    loff_t off = 0;
    ssize_t rc;

    /* 1. Default message read and chunked offset progression */
    reset_stub_counters();
    memset(out, 0, sizeof(out));
    rc = chardev_read(NULL, out, 5, &off);
    CHECK(rc == 5, "first chunk should return 5");
    CHECK(off == 5, "offset should advance to 5");
    CHECK(memcmp(out, "Hello", 5) == 0, "first chunk bytes mismatch");

    rc = chardev_read(NULL, out + 5, 64, &off);
    CHECK(rc == 18, "remaining default message should return 18");
    CHECK(off == 23, "offset should advance to 23");
    CHECK(memcmp(out, "Hello from char_device!", 23) == 0, "full default message mismatch");

    rc = chardev_read(NULL, out, 16, &off);
    CHECK(rc == 0, "read at EOF should return 0");
    CHECK(off == 23, "EOF read must not change offset");

    /* 2. Negative and NULL offsets must return -EINVAL without calling copy_to_user */
    reset_stub_counters();
    rc = chardev_read(NULL, out, 16, NULL);
    CHECK(rc == -EINVAL, "NULL offset must return -EINVAL");
    CHECK(stub_copy_to_calls == 0, "NULL offset must not call copy_to_user");

    loff_t neg_offsets[] = {{ -1, -64, LLONG_MIN }};
    for (size_t i = 0; i < sizeof(neg_offsets) / sizeof(neg_offsets[0]); i++) {{
        reset_stub_counters();
        off = neg_offsets[i];
        rc = chardev_read(NULL, out, 16, &off);
        CHECK(rc == -EINVAL, "negative offset must return -EINVAL");
        CHECK(off == neg_offsets[i], "negative offset must remain unchanged");
        CHECK(stub_copy_to_calls == 0, "negative offset must not call copy_to_user");
    }}

    /* 3. Large offsets (>= message_size, including > 32-bit) must return 0 */
    loff_t large_offsets[] = {{ 23, 1000, 0x100000000LL }};
    for (size_t i = 0; i < sizeof(large_offsets) / sizeof(large_offsets[0]); i++) {{
        reset_stub_counters();
        off = large_offsets[i];
        rc = chardev_read(NULL, out, 16, &off);
        CHECK(rc == 0, "offset >= message_size must return 0");
        CHECK(off == large_offsets[i], "large offset must remain unchanged");
        CHECK(stub_copy_to_calls == 0, "EOF offset must not call copy_to_user");
    }}

    /* 4. Zero-length read must return 0 without calling copy_to_user */
    reset_stub_counters();
    off = 0;
    rc = chardev_read(NULL, out, 0, &off);
    CHECK(rc == 0, "zero-length read must return 0");
    CHECK(off == 0, "zero-length read must keep offset 0");
    CHECK(stub_copy_to_calls == 0, "zero-length read must not call copy_to_user");

    /* 5. Large count values that overflow signed int must clamp cleanly on read */
    size_t large_counts[] = {{
        (size_t)0x80000000UL,
        (size_t)0xffffffffUL,
        (size_t)0x100000000ULL,
        SIZE_MAX
    }};
    for (size_t i = 0; i < sizeof(large_counts) / sizeof(large_counts[0]); i++) {{
        reset_stub_counters();
        memset(out, 0, sizeof(out));
        off = 6;
        rc = chardev_read(NULL, out, large_counts[i], &off);
        CHECK(rc == 17, "large-count read should return exact remaining bytes");
        CHECK(stub_copy_to_calls == 1, "large-count read should call copy_to_user once");
        CHECK(stub_last_to_n == 17UL, "copy_to_user length should be 17");
        CHECK(off == 23, "large-count read should advance offset to 23");
        CHECK(memcmp(out, "from char_device!", 17) == 0, "large-count read bytes mismatch");
    }}

    /* 6. copy_to_user full and partial faults must return -EFAULT without advancing offset */
    for (int mode = 1; mode <= 2; mode++) {{
        reset_stub_counters();
        stub_copy_to_fault_mode = mode;
        off = 4;
        rc = chardev_read(NULL, out, 10, &off);
        CHECK(rc == -EFAULT, "copy_to_user fault must return -EFAULT");
        CHECK(off == 4, "copy_to_user fault must leave offset unchanged");
    }}

    /* 7. Normal write and readback */
    reset_stub_counters();
    off = 0;
    rc = chardev_write(NULL, "stable-message", 14, &off);
    CHECK(rc == 14, "normal write must return 14");
    CHECK(message_size == 14, "message_size must update to 14");
    CHECK(message_buffer[14] == '\0', "message_buffer must be NUL-terminated");

    /* 8. copy_from_user full and partial faults must return -EFAULT and preserve previous buffer */
    for (int mode = 1; mode <= 2; mode++) {{
        reset_stub_counters();
        stub_copy_from_fault_mode = mode;
        rc = chardev_write(NULL, "CORRUPTED-DATA", 14, &off);
        CHECK(rc == -EFAULT, "copy_from_user fault must return -EFAULT");
        CHECK(message_size == 14, "message_size must remain unchanged after write fault");
        CHECK(strcmp(message_buffer, "stable-message") == 0, "message_buffer must stay intact after write fault");
    }}

    /* 9. Oversized writes (including counts overflowing signed int) must clamp to BUFFER_SIZE - 1 */
    for (size_t i = 0; i < sizeof(payload); i++) {{
        payload[i] = (char)('A' + (i % 26));
    }}
    size_t write_counts[] = {{
        BUFFER_SIZE,
        BUFFER_SIZE + 50,
        (size_t)0x80000000UL,
        (size_t)0xffffffffUL,
        (size_t)0x100000000ULL,
        SIZE_MAX
    }};
    for (size_t i = 0; i < sizeof(write_counts) / sizeof(write_counts[0]); i++) {{
        reset_stub_counters();
        rc = chardev_write(NULL, payload, write_counts[i], &off);
        CHECK(rc == BUFFER_SIZE - 1, "oversized write must clamp to BUFFER_SIZE - 1");
        CHECK(stub_copy_from_calls == 1, "oversized write must call copy_from_user once");
        CHECK(stub_last_from_n == (unsigned long)(BUFFER_SIZE - 1), "copy_from_user length must be BUFFER_SIZE - 1");
        CHECK(message_size == BUFFER_SIZE - 1, "message_size must equal BUFFER_SIZE - 1");
        CHECK(message_buffer[BUFFER_SIZE - 1] == '\0', "clamped write must NUL-terminate");
        CHECK(memcmp(message_buffer, payload, BUFFER_SIZE - 1) == 0, "clamped write payload mismatch");
    }}

    /* Read back the full clamped buffer */
    reset_stub_counters();
    memset(out, 0, sizeof(out));
    off = 0;
    rc = chardev_read(NULL, out, SIZE_MAX, &off);
    CHECK(rc == BUFFER_SIZE - 1, "readback of clamped buffer must return BUFFER_SIZE - 1");
    CHECK(memcmp(out, payload, BUFFER_SIZE - 1) == 0, "readback of clamped buffer mismatch");

    /* 10. Zero-length write clears the buffer without calling copy_from_user */
    reset_stub_counters();
    rc = chardev_write(NULL, payload, 0, &off);
    CHECK(rc == 0, "zero-length write must return 0");
    CHECK(stub_copy_from_calls == 0, "zero-length write must not call copy_from_user");
    CHECK(message_size == 0, "zero-length write must reset message_size to 0");
    CHECK(message_buffer[0] == '\0', "zero-length write must NUL-terminate at index 0");

    off = 0;
    rc = chardev_read(NULL, out, 32, &off);
    CHECK(rc == 0, "read after zero-length write must return 0");

    return 0;
}}
""".lstrip()

CONCURRENCY_HARNESS_TEMPLATE = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "{char_device_c}"

#define NUM_WRITERS 4
#define NUM_READERS 4
#define WRITER_ITERS 5000
#define READER_ITERS 10000
#define SHARED_OFFSET_READERS 4
#define SHARED_OFFSET_MSG_LEN 200

struct pattern_spec {{
    char ch;
    size_t len;
}};

static const struct pattern_spec PATTERNS[NUM_WRITERS] = {{
    {{ 'A', 255 }},
    {{ 'B', 191 }},
    {{ 'C', 127 }},
    {{ 'D', 63 }},
}};

static pthread_barrier_t start_barrier;
static int writers_done = 0;
static unsigned long torn_reads = 0;
static unsigned long bad_lengths = 0;
static loff_t shared_offset = 0;
static size_t shared_bytes_total = 0;
static int shared_read_errors = 0;

static int is_valid_pattern_len(char ch, size_t len) {{
    for (int i = 0; i < NUM_WRITERS; i++) {{
        if (PATTERNS[i].ch == ch && PATTERNS[i].len == len) {{
            return 1;
        }}
    }}
    return 0;
}}

static void *writer_thread(void *arg) {{
    int idx = *(const int *)arg;
    char payload[BUFFER_SIZE];
    loff_t off = 0;

    memset(payload, PATTERNS[idx].ch, PATTERNS[idx].len);
    payload[PATTERNS[idx].len] = '\0';

    pthread_barrier_wait(&start_barrier);
    for (int i = 0; i < WRITER_ITERS; i++) {{
        ssize_t rc = chardev_write(NULL, payload, PATTERNS[idx].len, &off);
        if (rc != (ssize_t)PATTERNS[idx].len) {{
            fprintf(stderr, "writer %d unexpected rc=%zd\n", idx, rc);
            exit(20);
        }}
    }}
    return NULL;
}}

static void *reader_thread(void *arg) {{
    (void)arg;
    char out[BUFFER_SIZE];

    pthread_barrier_wait(&start_barrier);
    for (int i = 0; i < READER_ITERS || !__atomic_load_n(&writers_done, __ATOMIC_ACQUIRE); i++) {{
        loff_t off = 0;
        ssize_t rc;

        memset(out, 0, sizeof(out));
        rc = chardev_read(NULL, out, BUFFER_SIZE, &off);
        if (rc <= 0) {{
            __atomic_fetch_add(&bad_lengths, 1, __ATOMIC_RELAXED);
            continue;
        }}
        char first = out[0];
        if (!is_valid_pattern_len(first, (size_t)rc)) {{
            __atomic_fetch_add(&bad_lengths, 1, __ATOMIC_RELAXED);
            continue;
        }}
        for (ssize_t j = 1; j < rc; j++) {{
            if (out[j] != first) {{
                __atomic_fetch_add(&torn_reads, 1, __ATOMIC_RELAXED);
                break;
            }}
        }}
    }}
    return NULL;
}}

static void *shared_offset_reader(void *arg) {{
    (void)arg;
    char out[16];
    size_t local_total = 0;

    pthread_barrier_wait(&start_barrier);
    for (;;) {{
        ssize_t rc = chardev_read(NULL, out, 1, &shared_offset);
        if (rc == 0) {{
            break;
        }}
        if (rc < 0 || rc != 1 || out[0] != 'Z') {{
            __atomic_fetch_add(&shared_read_errors, 1, __ATOMIC_RELAXED);
            break;
        }}
        local_total += (size_t)rc;
    }}
    __atomic_fetch_add(&shared_bytes_total, local_total, __ATOMIC_RELAXED);
    return NULL;
}}

int main(void) {{
    pthread_t writers[NUM_WRITERS];
    pthread_t readers[NUM_READERS];
    pthread_t shared_readers[SHARED_OFFSET_READERS];
    int writer_ids[NUM_WRITERS];
    char init_msg[BUFFER_SIZE];
    loff_t off = 0;

    /* Seed with a valid pattern so initial reads match PATTERNS. */
    memset(init_msg, PATTERNS[0].ch, PATTERNS[0].len);
    init_msg[PATTERNS[0].len] = '\0';
    if (chardev_write(NULL, init_msg, PATTERNS[0].len, &off) != (ssize_t)PATTERNS[0].len) {{
        fprintf(stderr, "initial write failed\n");
        return 1;
    }}

    pthread_barrier_init(&start_barrier, NULL, NUM_WRITERS + NUM_READERS);
    for (int i = 0; i < NUM_WRITERS; i++) {{
        writer_ids[i] = i;
        if (pthread_create(&writers[i], NULL, writer_thread, &writer_ids[i]) != 0) {{
            fprintf(stderr, "pthread_create writer failed\n");
            return 2;
        }}
    }}
    for (int i = 0; i < NUM_READERS; i++) {{
        if (pthread_create(&readers[i], NULL, reader_thread, NULL) != 0) {{
            fprintf(stderr, "pthread_create reader failed\n");
            return 3;
        }}
    }}

    for (int i = 0; i < NUM_WRITERS; i++) {{
        pthread_join(writers[i], NULL);
    }}
    __atomic_store_n(&writers_done, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < NUM_READERS; i++) {{
        pthread_join(readers[i], NULL);
    }}
    pthread_barrier_destroy(&start_barrier);

    if (torn_reads > 0 || bad_lengths > 0) {{
        fprintf(stderr, "concurrent read/write inconsistency: torn_reads=%lu bad_lengths=%lu\n",
                torn_reads, bad_lengths);
        return 4;
    }}

    /* Concurrent reads sharing a single loff_t must deliver each byte exactly once. */
    memset(init_msg, 'Z', SHARED_OFFSET_MSG_LEN);
    init_msg[SHARED_OFFSET_MSG_LEN] = '\0';
    if (chardev_write(NULL, init_msg, SHARED_OFFSET_MSG_LEN, &off) != SHARED_OFFSET_MSG_LEN) {{
        fprintf(stderr, "shared-offset seed write failed\n");
        return 5;
    }}
    shared_offset = 0;
    pthread_barrier_init(&start_barrier, NULL, SHARED_OFFSET_READERS);
    for (int i = 0; i < SHARED_OFFSET_READERS; i++) {{
        if (pthread_create(&shared_readers[i], NULL, shared_offset_reader, NULL) != 0) {{
            fprintf(stderr, "pthread_create shared reader failed\n");
            return 6;
        }}
    }}
    for (int i = 0; i < SHARED_OFFSET_READERS; i++) {{
        pthread_join(shared_readers[i], NULL);
    }}
    pthread_barrier_destroy(&start_barrier);

    if (shared_read_errors != 0 || shared_bytes_total != SHARED_OFFSET_MSG_LEN ||
        shared_offset != SHARED_OFFSET_MSG_LEN) {{
        fprintf(stderr, "shared offset mismatch: errors=%d total=%zu offset=%lld\n",
                shared_read_errors, shared_bytes_total, (long long)shared_offset);
        return 7;
    }}

    return 0;
}}
""".lstrip()

INTERRUPT_HARNESS_TEMPLATE = r"""
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>

#include "{char_device_c}"

int main(void) {{
    char out[BUFFER_SIZE];
    loff_t off = 3;
    ssize_t rc;

    /* Interrupted read must return -ERESTARTSYS without modifying offset. */
    __atomic_store_n(&stub_mutex_interrupt_next, 1, __ATOMIC_SEQ_CST);
    rc = chardev_read(NULL, out, 10, &off);
    if (rc != -ERESTARTSYS) {{
        fprintf(stderr, "interrupted read returned %zd, expected %d\n", rc, -ERESTARTSYS);
        return 1;
    }}
    if (off != 3) {{
        fprintf(stderr, "interrupted read modified offset to %lld\n", (long long)off);
        return 2;
    }}

    /* Interrupted write must return -ERESTARTSYS without modifying buffer or size. */
    size_t orig_size = message_size;
    char orig_buf[BUFFER_SIZE];
    memcpy(orig_buf, message_buffer, BUFFER_SIZE);

    __atomic_store_n(&stub_mutex_interrupt_next, 1, __ATOMIC_SEQ_CST);
    rc = chardev_write(NULL, "SHOULD-NOT-COMMIT", 17, &off);
    if (rc != -ERESTARTSYS) {{
        fprintf(stderr, "interrupted write returned %zd, expected %d\n", rc, -ERESTARTSYS);
        return 3;
    }}
    if (message_size != orig_size || memcmp(message_buffer, orig_buf, BUFFER_SIZE) != 0) {{
        fprintf(stderr, "interrupted write mutated buffer state\n");
        return 4;
    }}

    return 0;
}}
""".lstrip()


def _write_stub_headers(inc_dir: Path) -> None:
    for rel, stub in STUB_HEADERS.items():
        header = inc_dir / rel
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(stub, encoding="utf-8")


def _supports_tsan() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        probe = tmp_path / "tsan_probe.c"
        binary = tmp_path / "tsan_probe"
        probe.write_text(
            "#include <pthread.h>\n"
            "static void *worker(void *arg){(void)arg;return NULL;}\n"
            "int main(void){pthread_t t;"
            "if(pthread_create(&t,NULL,worker,NULL)!=0)return 1;"
            "return pthread_join(t,NULL);}\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                "gcc",
                "-pthread",
                "-O1",
                "-g",
                "-fsanitize=thread",
                str(probe),
                "-o",
                str(binary),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return False
        try:
            run_res = subprocess.run(
                [str(binary)],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return run_res.returncode == 0 and "ThreadSanitizer" not in run_res.stderr


class CharDeviceBoundsTests(unittest.TestCase):
    def test_avoids_signed_int_narrowing_and_checks_copy_faults(self) -> None:
        source = CHAR_DEVICE_C.read_text(encoding="utf-8")
        self.assertNotIn("(int)count", source)
        self.assertNotIn("(int)(message_size", source)
        self.assertIn("static size_t message_size", source)
        self.assertIn("-EINVAL", source)
        self.assertIn("-EFAULT", source)
        self.assertIn("copy_to_user(", source)
        self.assertIn("copy_from_user(", source)

    def test_serializes_shared_state_with_mutex(self) -> None:
        source = CHAR_DEVICE_C.read_text(encoding="utf-8")
        self.assertIn("#include <linux/mutex.h>", source)
        self.assertIn("DEFINE_MUTEX(chardev_lock)", source)
        self.assertIn("mutex_lock_interruptible(&chardev_lock)", source)
        self.assertIn("mutex_unlock(&chardev_lock)", source)
        self.assertIn("-ERESTARTSYS", source)

    @unittest.skipUnless(shutil.which("gcc"), "gcc is required")
    def test_read_and_write_bounds_large_counts_and_copy_faults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inc_dir = tmp_path / "include"
            _write_stub_headers(inc_dir)

            obj = tmp_path / "char_device.o"
            obj_res = subprocess.run(
                [
                    "gcc",
                    "-std=gnu11",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-parameter",
                    "-Wdeclaration-after-statement",
                    "-Wframe-larger-than=1024",
                    "-Werror",
                    "-O1",
                    "-pthread",
                    "-isystem",
                    str(inc_dir),
                    "-c",
                    str(CHAR_DEVICE_C),
                    "-o",
                    str(obj),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                obj_res.returncode,
                0,
                f"char_device.c object check failed:\nstdout:\n{obj_res.stdout}\nstderr:\n{obj_res.stderr}",
            )

            harness = tmp_path / "harness.c"
            binary = tmp_path / "harness"
            harness.write_text(
                HARNESS_TEMPLATE.format(char_device_c=CHAR_DEVICE_C.as_posix()),
                encoding="utf-8",
            )
            compile_res = subprocess.run(
                [
                    "gcc",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-parameter",
                    "-Werror",
                    "-pthread",
                    f"-I{inc_dir}",
                    str(harness),
                    "-o",
                    str(binary),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"gcc failed:\nstdout:\n{compile_res.stdout}\nstderr:\n{compile_res.stderr}",
            )
            run_res = subprocess.run(
                [str(binary)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                run_res.returncode,
                0,
                f"harness failed:\nstdout:\n{run_res.stdout}\nstderr:\n{run_res.stderr}",
            )

    @unittest.skipUnless(shutil.which("gcc"), "gcc is required")
    def test_concurrent_read_write_has_no_torn_reads_or_data_races(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inc_dir = tmp_path / "include"
            _write_stub_headers(inc_dir)

            harness = tmp_path / "concurrency_harness.c"
            binary = tmp_path / "concurrency_harness"
            harness.write_text(
                CONCURRENCY_HARNESS_TEMPLATE.format(char_device_c=CHAR_DEVICE_C.as_posix()),
                encoding="utf-8",
            )
            flags = [
                "gcc",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Werror",
                "-pthread",
                "-O1",
                "-g",
            ]
            if _supports_tsan():
                flags.append("-fsanitize=thread")
            flags.extend([f"-I{inc_dir}", str(harness), "-o", str(binary)])
            compile_res = subprocess.run(flags, capture_output=True, text=True, check=False)
            self.assertEqual(
                compile_res.returncode,
                0,
                f"gcc failed:\nstdout:\n{compile_res.stdout}\nstderr:\n{compile_res.stderr}",
            )
            run_res = subprocess.run(
                [str(binary)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                run_res.returncode,
                0,
                f"concurrency harness failed:\nstdout:\n{run_res.stdout}\nstderr:\n{run_res.stderr}",
            )
            self.assertNotIn("WARNING: ThreadSanitizer", run_res.stderr)

    @unittest.skipUnless(shutil.which("gcc"), "gcc is required")
    def test_interrupted_mutex_lock_returns_erestartsys_without_mutating_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inc_dir = tmp_path / "include"
            _write_stub_headers(inc_dir)

            harness = tmp_path / "interrupt_harness.c"
            binary = tmp_path / "interrupt_harness"
            harness.write_text(
                INTERRUPT_HARNESS_TEMPLATE.format(char_device_c=CHAR_DEVICE_C.as_posix()),
                encoding="utf-8",
            )
            compile_res = subprocess.run(
                [
                    "gcc",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-parameter",
                    "-Werror",
                    "-pthread",
                    f"-I{inc_dir}",
                    str(harness),
                    "-o",
                    str(binary),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"gcc failed:\nstdout:\n{compile_res.stdout}\nstderr:\n{compile_res.stderr}",
            )
            run_res = subprocess.run(
                [str(binary)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                run_res.returncode,
                0,
                f"interrupt harness failed:\nstdout:\n{run_res.stdout}\nstderr:\n{run_res.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
