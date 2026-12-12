#pragma once

// Thread placement and CPU use of the Darwin layer (runtime audit D4 and D2, docs/runtime-audit.md, phase 2 steps 6
// and 7). The game is GPU-bound in the open world, so these switches are about wasted CPU time and heat and about
// where the frame's threads run, not about raw throughput; each one is an A/B arm for a phone run.
//
// Every setter is meant to be called once at start, before the game's threads exist (launcher -> JNI, like
// set_legacy_sync). The launcher calls come before the log file is open, so the setters' own lines only reach logcat:
// one "Thread policy" line with every value, and one "CPU layout" line, are written to the log file the first time
// a thread starts or asks for a QoS class after the file is open.
//
// Implementation: darwin_threads.cpp (policy, affinity, CPU count, sched_yield); darwin_sysctl_env.cpp answers the
// CPU-count keys through reported_cpu_count(); darwin_crt.cpp binds the game's _sched_yield to darwin_sched_yield.

#include <cstdint>

namespace cyport::darwin {

// D4a - NEW DEFAULT (true). The runtime's own frame threads (Metal completion, present / frame-generation pacer,
// AudioQueue worker) call apply_runtime_thread_policy() at their start and get the priority of
// the game's QoS USER_INTERACTIVE threads (nice -4; nice 0 when the QoS mapping is off by the marker cyport_no_qos)
// and a 10 us timer slack (Android's default for a foreground app is 50 us, which a deadline sleep of the pacer
// overshoots by up to that much). false = old path: those threads keep the nice value and timer slack they inherited
// from whichever thread created them.
void set_runtime_thread_policy(bool enabled);

// D4b - Launcher toggle (0x1000) since 0.1.311 (was hardcoded ON with no opt-out in 0.1.303, default false before
// that). Threads that ask for QoS USER_INTERACTIVE (0x21) or USER_INITIATED (0x19) - in this game GameThread and
// redDispatcher1-7 - and the runtime threads under D4a are bound to the big cores: every core except the slowest
// class, when that class is a little cluster, found at run time from /sys/devices/system/cpu/cpuN/cpufreq/
// cpuinfo_max_freq (or cpu_capacity), the MIDR part number (regs/identification/midr_el1, /proc/cpuinfo fallback)
// and cpu_capacity, intersected with the cores the process may use (its cpuset / the launcher's CPU mask). On an
// all-big-core SoC (Dimensity 9400/9400+: no cluster under 2.20 GHz, no efficiency-core part, and the capacity
// test only votes when the slowest cluster's core type is unreadable) every core counts as big and no
// sched_setaffinity happens at all, so ADPF and Android EAS schedule across all of them. A thread that later asks
// for a lower class is unbound again. Threads the game creates from a bound thread start unbound.
void set_big_core_affinity(bool enabled);

// D4c - EXPERIMENT (default 0 = the cores the process may use: its cpuset and the launcher's "CPU cores" mask, which
// jni_bridge applies to every thread before the game starts). The number of CPUs the game is told, everywhere it can
// read it here: sysctl hw.ncpu / hw.activecpu / hw.physicalcpu(_max) / hw.logicalcpu(_max), sysctl {CTL_HW, HW_NCPU}
// and {CTL_HW, HW_AVAILCPU}, sysconf _SC_NPROCESSORS_CONF (57) / _SC_NPROCESSORS_ONLN (58), and NSProcessInfo
// processorCount / activeProcessorCount through darwin_reported_cpu_count(). Values above 256 are clamped.
void set_reported_cpu_count(int count);

// D2 - DEFAULT since 0.1.311 (was an experiment, default false; 0.1.302 hardcoded it on while the log line
// reported the flag bit). sched_yield is staged per thread: the first calls of a run of consecutive calls
// from one call site pause ~300 ns in user space (no system call), the next ones call sched_yield, and from the 65th
// call on each one sleeps 50 us. The launcher toggle (0x2000) is kept as an explicit enable but no longer gates it:
// apply_ab_switches() turns it on unconditionally, and the Darwin default is on too, so a run with launcher flags
// 0x0 keeps staged yield. false = every call is a plain sched_yield (counted in both modes; the "Darwin yield"
// log line shows the calls of each stage and the call sites of long runs). There is no opt-out short of a rebuild:
// the toggle bit (0x2000) can only turn on what is already on.
void set_staged_yield(bool enabled);

// One line with every switch, and the CPU layout, written to the log file once it is open. The setters do NOT call
// this (they used to fire it on the first call, before the other switches were set); apply_ab_switches() calls it
// once with every switch applied, and apply_runtime_thread_policy() calls it for paths where that never ran.
void log_thread_policy_once();

// The runtime's own frame threads call this as their first statement (after naming themselves). `role` is a short
// word for the log, e.g. "completion", "present", "audio-queue". Cheap; never blocks; logs what it did
// (and any refusal by the kernel with its errno).
void apply_runtime_thread_policy(const char* role);

// Threads that run the game's work without asking for a QoS class of their own (the GCD queue workers): under the
// affinity experiment, drops a big-core binding inherited from the thread that created them. No-op otherwise.
void reset_inherited_affinity();

// The CPU count the game is told (the override, or the cores the process may use: device::usable_cpu_count() —
// narrowed to the big cores inside the cpuset when big-core affinity is on and genuinely restricts the pool, 0.1.311).
int reported_cpu_count();
// true while the launcher's experiment override decides that count.
bool reported_cpu_count_is_override();

}  // namespace cyport::darwin

// The same as cyport::darwin::reported_cpu_count(), for C-style callers (frameworks_core.cpp's NSProcessInfo).
extern "C" int darwin_reported_cpu_count();

// The game's _sched_yield import (darwin_crt.cpp binds it here).
extern "C" int darwin_sched_yield();
