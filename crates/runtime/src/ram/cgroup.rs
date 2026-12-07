//! The memory limit of the control group the process runs in.
//!
//! A server in a container or in a systemd scope with `MemoryMax` may use less than the machine
//! has: the kernel kills it when its group holds more than the group's limit, page-locked memory
//! included. `/proc/meminfo` says what the machine has, not what the group allows, so the engine
//! reads the group's limit too and plans with the lower ([`super::Meminfo`]).
//!
//! - **cgroup v2:** `memory.max` (the limit) and `memory.high` (above it the group is throttled
//!   and reclaimed hard), `memory.current` (what the group holds now) and the `inactive_file` of
//!   `memory.stat` (page cache the kernel can take back first, as `MemAvailable` counts it).
//! - **cgroup v1:** `memory.limit_in_bytes`, `memory.usage_in_bytes` and `total_inactive_file`.
//!
//! The limit of every group above the process's binds it as well, so every level up to the root
//! of the mount is read and the lowest counts. A level without a limit (`max`, v1's
//! "unlimited") and the root of the hierarchy, which has no limit files, bind nothing.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// A limit at or above this is v1's way to say "none" (`PAGE_COUNTER_MAX` in pages, rounded).
const NO_LIMIT: u64 = 1 << 62;

/// The groups whose limits bind the process: its own and every one above it, up to the mount of
/// the hierarchy that has the memory controller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Cgroup {
    /// The directories of the groups, the process's first.
    levels: Vec<PathBuf>,
    /// Whether the memory controller is cgroup v1's.
    v1: bool,
}

impl Cgroup {
    /// The groups of this process, read once (`/proc/self/cgroup`, `/proc/self/mountinfo`);
    /// `None` when the memory controller is not mounted or the process's group is not under it.
    pub(crate) fn of_this_process() -> Option<&'static Self> {
        static THIS: OnceLock<Option<Cgroup>> = OnceLock::new();
        THIS.get_or_init(|| {
            let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
            let mounts = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
            Self::find(&groups, &mounts)
        })
        .as_ref()
    }

    /// The groups of a process whose `/proc/<pid>/cgroup` reads `groups` and whose
    /// `/proc/<pid>/mountinfo` reads `mounts`. cgroup v1's memory controller where it is
    /// mounted, else the unified hierarchy of v2.
    pub(crate) fn find(groups: &str, mounts: &str) -> Option<Self> {
        let mut v1_path = None;
        let mut v2_path = None;
        for line in groups.lines() {
            let mut fields = line.splitn(3, ':');
            let (Some(id), Some(controllers), Some(path)) =
                (fields.next(), fields.next(), fields.next())
            else {
                continue;
            };
            if id == "0" && controllers.is_empty() {
                v2_path = Some(path);
            } else if controllers.split(',').any(|c| c == "memory") {
                v1_path = Some(path);
            }
        }
        let mut v1_mount = None;
        let mut v2_mount = None;
        for line in mounts.lines() {
            // `id parent major:minor root mount-point options [optional...] - type source super`
            let Some((before, after)) = line.split_once(" - ") else {
                continue;
            };
            let fields: Vec<&str> = before.split(' ').collect();
            let theirs: Vec<&str> = after.split(' ').collect();
            let (Some(root), Some(point), Some(kind)) =
                (fields.get(3), fields.get(4), theirs.first())
            else {
                continue;
            };
            let options = theirs.get(2).copied().unwrap_or("");
            match *kind {
                "cgroup2" => v2_mount = Some((unescape(root), unescape(point))),
                "cgroup" if options.split(',').any(|o| o == "memory") => {
                    v1_mount = Some((unescape(root), unescape(point)));
                }
                _ => {}
            }
        }
        let (path, (root, point), v1) = match (v1_path, v1_mount, v2_path, v2_mount) {
            (Some(path), Some(mount), _, _) => (path, mount, true),
            (_, _, Some(path), Some(mount)) => (path, mount, false),
            _ => return None,
        };
        // The mount shows the hierarchy from its root on: a group of the process below it lies at
        // the path less that root (a container's mount begins at its own group).
        let inside = Path::new(path).strip_prefix(&root).ok()?;
        let mut dir = point.join(inside);
        let mut levels = Vec::new();
        loop {
            levels.push(dir.clone());
            if dir == point || !dir.pop() || !dir.starts_with(&point) {
                break;
            }
        }
        Some(Self { levels, v1 })
    }

    /// The lowest limit of the groups, in bytes; `None` when none has one.
    pub(crate) fn limit(&self) -> Option<u64> {
        self.levels.iter().filter_map(|dir| self.limit_of(dir)).min()
    }

    /// What the process may still take before a group's limit binds it: per group with a limit,
    /// the limit less what the group holds, plus the page cache it holds that the kernel takes
    /// back first; the lowest of them. `None` when no group has a limit.
    pub(crate) fn available(&self) -> Option<u64> {
        self.levels
            .iter()
            .filter_map(|dir| {
                let limit = self.limit_of(dir)?;
                let (usage, inactive) = match self.v1 {
                    false => ("memory.current", "inactive_file"),
                    true => ("memory.usage_in_bytes", "total_inactive_file"),
                };
                let held = number(&dir.join(usage))?;
                let cache = std::fs::read_to_string(dir.join("memory.stat"))
                    .ok()
                    .and_then(|text| stat_field(&text, inactive))
                    .unwrap_or(0);
                Some(limit.saturating_sub(held.saturating_sub(cache.min(held))))
            })
            .min()
    }

    /// The limit of the group in `dir`, if it has one.
    fn limit_of(&self, dir: &Path) -> Option<u64> {
        let limits: &[&str] = match self.v1 {
            false => &["memory.max", "memory.high"],
            true => &["memory.limit_in_bytes"],
        };
        limits.iter().filter_map(|name| number(&dir.join(name))).filter(|b| *b < NO_LIMIT).min()
    }
}

/// The number in a limit file; `None` for `max` and for a file that is not there.
fn number(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The value of `name` in the text of a `memory.stat`.
fn stat_field(text: &str, name: &str) -> Option<u64> {
    text.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(' ')?.trim().parse().ok())
}

/// A path of `mountinfo` with its octal escapes (`\040` for a space) undone.
fn unescape(text: &str) -> PathBuf {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let octal = bytes.get(i + 1..i + 4).filter(|d| d.iter().all(|b| (b'0'..=b'7').contains(b)));
        match (bytes[i], octal) {
            (b'\\', Some(d)) => {
                let value = d.iter().fold(0u32, |value, digit| value * 8 + u32::from(digit - b'0'));
                out.push(u8::try_from(value).unwrap_or(b'?'));
                i += 4;
            }
            (b, _) => {
                out.push(b);
                i += 1;
            }
        }
    }
    PathBuf::from(String::from_utf8_lossy(&out).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory of its own under the target's temporary directory.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ares-cgroup-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(dir: &Path, name: &str, text: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(name), text).unwrap();
    }

    /// A systemd scope with `MemoryMax` (speed35's small machine ran in a 14 GiB scope): its
    /// limit binds the process, its usage less its inactive page cache is what it holds, and a
    /// tighter `memory.high` of the slice above binds as well.
    #[test]
    fn a_scope_with_memory_max_bounds_what_the_process_may_take() {
        let gib = 1u64 << 30;
        let root = scratch("v2");
        let mount = root.join("sys fs cgroup");
        let scope = mount.join("user.slice/run-1.scope");
        write(&scope, "memory.max", &format!("{}\n", 14 * gib));
        write(&scope, "memory.high", "max\n");
        write(&scope, "memory.current", &format!("{}\n", 5 * gib));
        write(&scope, "memory.stat", &format!("anon 1\ninactive_file {}\nactive_file 7\n", gib));
        write(&mount.join("user.slice"), "memory.max", "max\n");
        let groups = "0::/user.slice/run-1.scope\n";
        let mounts = format!(
            "22 1 0:21 / /proc rw - proc proc rw\n\
             47 45 0:30 / {} rw,nosuid shared:7 - cgroup2 cgroup2 rw,nsdelegate\n",
            mount.display().to_string().replace(' ', "\\040")
        );
        let group = Cgroup::find(groups, &mounts).unwrap();
        assert!(!group.v1);
        assert_eq!(group.levels, [scope.clone(), mount.join("user.slice"), mount.clone()]);
        assert_eq!(group.limit(), Some(14 * gib));
        // 14 GiB less the 4 GiB it holds beyond reclaimable page cache.
        assert_eq!(group.available(), Some(10 * gib));
        // The slice above throttles at 12 GiB: that binds.
        write(&mount.join("user.slice"), "memory.high", &format!("{}\n", 12 * gib));
        write(&mount.join("user.slice"), "memory.current", &format!("{}\n", 9 * gib));
        assert_eq!(group.limit(), Some(12 * gib));
        assert_eq!(group.available(), Some(3 * gib));
        // No limit anywhere: nothing binds.
        for level in ["user.slice", "user.slice/run-1.scope"] {
            write(&mount.join(level), "memory.max", "max\n");
            write(&mount.join(level), "memory.high", "max\n");
        }
        assert_eq!((group.limit(), group.available()), (None, None));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A container sees the hierarchy from its own group on, and cgroup v1's memory controller
    /// says "unlimited" with a huge number.
    #[test]
    fn a_containers_v1_memory_controller_is_read_from_its_own_root() {
        let gib = 1u64 << 30;
        let root = scratch("v1");
        let mount = root.join("memory");
        write(&mount, "memory.limit_in_bytes", &format!("{}\n", 8 * gib));
        write(&mount, "memory.usage_in_bytes", &format!("{}\n", 3 * gib));
        write(&mount, "memory.stat", "cache 5\ntotal_inactive_file 1073741824\n");
        let groups = "12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n0::/\n";
        let mounts = format!(
            "30 25 0:26 /docker/abc {} rw,nosuid - cgroup cgroup rw,memory\n\
             31 25 0:27 /docker/abc /sys/fs/cgroup/cpu rw - cgroup cgroup rw,cpu,cpuacct\n",
            mount.display()
        );
        let group = Cgroup::find(groups, &mounts).unwrap();
        assert!(group.v1);
        assert_eq!(group.levels, std::slice::from_ref(&mount));
        assert_eq!(group.limit(), Some(8 * gib));
        assert_eq!(group.available(), Some(6 * gib));
        write(&mount, "memory.limit_in_bytes", "9223372036854771712\n");
        assert_eq!(group.limit(), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_process_without_a_memory_controller_has_no_group() {
        let proc_mounts = "22 1 0:21 / /proc rw - proc proc rw\n";
        assert_eq!(Cgroup::find("0::/user.slice\n", proc_mounts), None);
        assert_eq!(Cgroup::find("", ""), None);
        // A group outside the mount's root is not one the process can read.
        let mounts = "47 45 0:30 /other /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
        assert_eq!(Cgroup::find("0::/user.slice\n", mounts), None);
        assert_eq!(unescape("/a\\040b\\134c"), PathBuf::from("/a b\\c"));
    }
}
