//! What Linux's amdgpu driver says of an AMD card: how much of its memory this process and
//! every other one holds, its target and its link. It stands for NVML ([`crate::nvml`]) on
//! AMD's cards.
//!
//! All of it is files the kernel writes when they are read (`drivers/gpu/drm/amd` of Linux 6.18):
//! no library, no context on the card, some microseconds a file.
//!
//! - `/sys/bus/pci/devices/<address>/mem_info_vram_{total,used}`: the card's memory, and what is
//!   taken of it by everyone, the kernel included. HIP's own count of what is free leaves out what
//!   programs that draw hold there, since the kernel would move it out for a compute process.
//! - `/sys/class/kfd/kfd/topology/nodes/*`: the cards the compute driver knows, with their target.
//! - `/sys/class/kfd/kfd/proc/<pid>/vram_<gpu id>`: what each compute process allocated on a card.
//!   Its numbers are those of the first pid namespace. In a container the process reads the
//!   counters of its own open files of the card instead (`/proc/self/fdinfo`, "drm-memory-vram").
//!
//! Nothing here loads HIP, so the server asks it on every machine before it decides to.

use std::fs::{read_dir, read_link, read_to_string};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::device::PciAddress;
use crate::error::{Error, Result};
use crate::hip::Gfx;
use crate::nvml::{DeviceUse, Process};

/// The PCI vendor of AMD's graphics cards; its processors and their root ports are 0x1022.
const AMD_CARDS: &str = "0x1002";

/// The link of `/proc/self/ns/pid` in the first pid namespace (`PROC_PID_INIT_INO`).
const FIRST_PID_NAMESPACE: &str = "pid:[4026531836]";

/// An AMD GPU the kernel's compute driver knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmdGpu {
    pub pci: PciAddress,
    pub gfx: Gfx,
    /// The compute driver's number of it, which names its files.
    pub gpu_id: u32,
}

/// Where the files are read: the system's trees, or a test's.
struct Trees {
    sys: PathBuf,
    /// `/proc/self`.
    own: PathBuf,
}

impl Trees {
    fn system() -> Self {
        Self { sys: "/sys".into(), own: "/proc/self".into() }
    }

    fn card(&self, pci: PciAddress) -> PathBuf {
        self.sys.join("bus/pci/devices").join(pci.to_string())
    }

    fn gpus(&self) -> Vec<AmdGpu> {
        let Ok(nodes) = read_dir(self.sys.join("class/kfd/kfd/topology/nodes")) else {
            return Vec::new();
        };
        let mut found: Vec<AmdGpu> =
            nodes.flatten().filter_map(|node| gpu_of_node(&node.path())).collect();
        found.sort_by_key(|gpu| (gpu.pci.domain, gpu.pci.bus, gpu.pci.device));
        found
    }

    /// Whether the numbers of the compute driver's processes are those this process sees.
    fn sees_first_pids(&self) -> bool {
        read_link(self.own.join("ns/pid"))
            .is_ok_and(|namespace| namespace.as_os_str() == FIRST_PID_NAMESPACE)
    }

    /// What this process and each other compute process hold on `gpu`, by the compute driver.
    fn compute_processes(&self, gpu: &AmdGpu, me: u32) -> (u64, Vec<Process>) {
        let (mut own, mut others) = (0, Vec::new());
        let Ok(processes) = read_dir(self.sys.join("class/kfd/kfd/proc")) else {
            return (own, others);
        };
        for process in processes.flatten() {
            let pid = process.file_name().to_str().and_then(|name| name.parse::<u32>().ok());
            let bytes = number(&process.path().join(format!("vram_{}", gpu.gpu_id)));
            match (pid, bytes) {
                (Some(pid), Some(bytes)) if pid == me => own = bytes,
                (Some(pid), Some(bytes)) if bytes > 0 => {
                    others.push(Process { pid, bytes: Some(bytes) });
                }
                _ => {}
            }
        }
        (own, others)
    }

    /// What this process holds on the card at `pci` by the counters of its open files of it:
    /// one count for each client, whose files may be several.
    fn own_files(&self, pci: PciAddress) -> u64 {
        let Ok(files) = read_dir(self.own.join("fd")) else { return 0 };
        let (mut clients, mut bytes) = (Vec::new(), 0);
        for file in files.flatten() {
            if !read_link(file.path()).is_ok_and(|to| to.starts_with("/dev/dri")) {
                continue;
            }
            let info = self.own.join("fdinfo").join(file.file_name());
            let Some((client, held)) =
                read_to_string(info).ok().and_then(|text| client_of(&text, pci))
            else {
                continue;
            };
            if !clients.contains(&client) {
                clients.push(client);
                bytes += held;
            }
        }
        bytes
    }

    /// [`device_use`] in these trees, for the process `me`.
    fn device_use(&self, pci: PciAddress, me: u32) -> Option<Result<DeviceUse>> {
        let card = self.card(pci);
        let vram = |what: &str| number(&card.join(format!("mem_info_{what}")));
        let mut total = vram("vram_total")?;
        let mut used = vram("vram_used")?;
        let Some(gpu) = self.gpus().into_iter().find(|gpu| gpu.pci == pci) else {
            return Some(Err(Error::Amdgpu(format!(
                "the kernel's compute driver (/sys/class/kfd) does not know the card at {pci}"
            ))));
        };
        // An integrated GPU has a piece of the system's memory set aside for it, and compute
        // memory comes from the rest where that is larger (`apu_prefer_gtt`).
        if gpu.gfx.is_integrated()
            && let (Some(all), Some(taken)) = (vram("gtt_total"), vram("gtt_used"))
            && all > total
        {
            (total, used) = (all, taken);
        }
        let (own, mut others) = if self.sees_first_pids() {
            self.compute_processes(&gpu, me)
        } else {
            (self.own_files(pci), Vec::new())
        };
        let named: u64 = others.iter().filter_map(|process| process.bytes).sum();
        let rest = used.saturating_sub(own + named);
        if rest > 0 {
            others.push(Process { pid: NOBODY, bytes: Some(rest) });
        }
        let free = total.saturating_sub(used);
        Some(Ok(DeviceUse { total, free, reserved: 0, own, others, display: false }))
    }

    /// [`link_directory`] in these trees.
    fn link_directory(&self, pci: PciAddress) -> PathBuf {
        let card = self.card(pci);
        let of_the_card =
            |at: &Path| read_to_string(at.join("vendor")).is_ok_and(|v| v.trim() == AMD_CARDS);
        let Ok(mut at) = card.canonicalize() else { return card };
        while of_the_card(&at)
            && let Some(above) = at.parent().filter(|above| of_the_card(above))
        {
            at = above.to_owned();
        }
        at
    }
}

/// The process of [`DeviceUse::others`] that stands for what no compute process holds: the
/// programs that draw, and what the kernel keeps on the card.
const NOBODY: u32 = 0;

/// The number in the file at `path`.
fn number(path: &Path) -> Option<u64> {
    read_to_string(path).ok()?.trim().parse().ok()
}

/// The GPU of a node of the compute driver's topology; `None` for a processor's.
fn gpu_of_node(node: &Path) -> Option<AmdGpu> {
    let text = read_to_string(node.join("properties")).ok()?;
    let property = |name: &str| -> Option<u32> {
        let line = text.lines().find(|line| line.split(' ').next() == Some(name))?;
        line.split(' ').nth(1)?.parse().ok()
    };
    // 120001 is gfx1201: the major version, the minor one and the stepping, each of two decimal
    // digits, of which a name writes the last two in one hexadecimal digit each.
    let version = property("gfx_target_version").filter(|version| *version > 0)?;
    let name = format!("gfx{}{:x}{:x}", version / 10_000, version / 100 % 100, version % 100);
    let location = property("location_id")?;
    Some(AmdGpu {
        pci: PciAddress {
            domain: property("domain").unwrap_or(0),
            bus: location >> 8 & 0xff,
            device: location >> 3 & 0x1f,
        },
        gfx: Gfx::parse(&name)?,
        gpu_id: u32::try_from(number(&node.join("gpu_id"))?).ok()?,
    })
}

/// The client and its bytes of the card at `pci` in the text of one open file's `fdinfo`
/// (`Documentation/gpu/drm-usage-stats.rst`).
fn client_of(text: &str, pci: PciAddress) -> Option<(u64, u64)> {
    let value = |name: &str| {
        text.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(':')).map(str::trim)
    };
    if value("drm-driver") != Some("amdgpu") || value("drm-pdev") != Some(&pci.to_string()) {
        return None;
    }
    let client = value("drm-client-id")?.parse().ok()?;
    let kib: u64 = value("drm-memory-vram")?.split(' ').next()?.parse().ok()?;
    Some((client, kib << 10))
}

/// The AMD GPUs of this machine that ROCm can drive, by their PCI address. Empty without the
/// amdgpu driver.
pub fn amd_gpus() -> Vec<AmdGpu> {
    Trees::system().gpus()
}

/// What the amdgpu driver reports of the device at `pci` ([`crate::device_use`]); `None` when it
/// does not drive it.
pub(crate) fn device_use(pci: PciAddress) -> Option<Result<DeviceUse>> {
    Trees::system().device_use(pci, std::process::id())
}

/// What this process knows of a card's memory from one look at it to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Known {
    /// What nobody held at the last look ([`NOBODY`]).
    nobodys: u64,
    /// What this process has given back since then, and when it did last.
    given_back: u64,
    last: Option<Instant>,
}

/// The cards this process has opened.
static KNOWN: Mutex<Vec<(PciAddress, Known)>> = Mutex::new(Vec::new());

/// Runs `f` on what is known of the card at `pci`; `None` before [`opened`].
fn known<T>(pci: PciAddress, f: impl FnOnce(&mut Known) -> T) -> Option<T> {
    let mut all = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    all.iter_mut().find(|(card, _)| *card == pci).map(|(_, known)| f(known))
}

/// Takes the first look at the card at `pci`, before the process allocates anything there: what
/// it gives back later is told from the memory of others by it ([`free_once_wiped`]).
pub(crate) fn opened(pci: PciAddress) {
    if known(pci, |_| ()).is_none()
        && let Some(Ok(seen)) = device_use(pci)
    {
        let first = Known { nobodys: nobodys(&seen), ..Known::default() };
        KNOWN.lock().unwrap_or_else(|e| e.into_inner()).push((pci, first));
    }
}

/// Notes that this process freed `bytes` of the card at `pci` just now.
pub(crate) fn gave_back(pci: PciAddress, bytes: u64) {
    known(pci, |known| {
        known.given_back += bytes;
        known.last = Some(Instant::now());
    });
}

/// What is free on the card at `pci` once the kernel has wiped what this process gave back.
///
/// The kernel clears a compute process's memory when it is freed (`amdgpu_bo_release_notify`) and
/// takes it off `mem_info_vram_used` only after that, some milliseconds behind the free.
/// Until then nobody holds it by the files, as nobody holds the desktop's memory. So where this
/// process gave memory back and what nobody holds has grown since the last look, this waits until
/// it is back, at most until [`WIPED_WITHIN`] after the free: then others have grown. The count
/// of a load that follows an unload would miss the last model's memory otherwise.
pub(crate) fn free_once_wiped(pci: PciAddress) -> Option<u64> {
    let before = known(pci, |known| *known).unwrap_or_default();
    // Not under the lock: a step of another model may free memory meanwhile.
    let (free, nobodys) = settled(|| device_use(pci)?.ok(), before, WIPED_WITHIN)?;
    known(pci, |known| {
        known.nobodys = nobodys;
        known.given_back = known.given_back.saturating_sub(before.given_back);
    });
    Some(free)
}

/// How long the kernel may take to wipe what was freed: a full card of 32 GiB at 16 GiB/s.
const WIPED_WITHIN: Duration = Duration::from_secs(2);

/// Growth of what nobody holds that is not waited for.
const UNNOTICED: u64 = 8 << 20;

/// What is free and what nobody holds by `look`: at once where the process gave nothing back
/// since the look `before` or did so longer ago than `within`; otherwise when what nobody holds
/// is no more than it was, or has fallen by all that was given back, or `within` has passed.
fn settled(
    mut look: impl FnMut() -> Option<DeviceUse>,
    before: Known,
    within: Duration,
) -> Option<(u64, u64)> {
    let mut wiped = None;
    loop {
        let seen = look()?;
        let nobodys = nobodys(&seen);
        let wiped =
            *wiped.get_or_insert(before.nobodys.max(nobodys.saturating_sub(before.given_back)));
        let over = before.given_back <= UNNOTICED
            || before.last.is_none_or(|last| last.elapsed() >= within);
        if over || nobodys <= wiped + UNNOTICED {
            return Some((seen.free, nobodys));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// What no compute process holds of a card.
fn nobodys(seen: &DeviceUse) -> u64 {
    seen.others.iter().filter(|other| other.pid == NOBODY).filter_map(|other| other.bytes).sum()
}

/// How much of the memory of the card at `pci` the processor reaches directly, and how much it
/// has: less than all without a resizable BAR. `None` where another driver has the card.
pub fn visible_memory(pci: PciAddress) -> Option<(u64, u64)> {
    let card = Trees::system().card(pci);
    Some((
        number(&card.join("mem_info_vis_vram_total"))?,
        number(&card.join("mem_info_vram_total"))?,
    ))
}

/// The directory of Linux's files (`current_link_speed` and the like) on the link between the
/// machine and the device at `pci`.
///
/// It is the device's own, but for an AMD card with a PCIe switch on its board (RDNA cards have
/// one): the GPU's own link is the one to that switch, always as fast as it can be, and the
/// slot's is the one of the switch's upper port.
pub fn link_directory(pci: PciAddress) -> PathBuf {
    Trees::system().link_directory(pci)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{create_dir_all, write};
    use std::os::unix::fs::symlink;

    const MIB: u64 = 1 << 20;
    const CARD: PciAddress = PciAddress { domain: 0, bus: 3, device: 0 };

    /// A machine with an RX 9070 XT behind the switch on its board, in a directory of its own.
    struct Machine(PathBuf);

    impl Machine {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir().join(format!("ares-kfd-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let machine = Self(root);
            let root_port = "sys/devices/pci0000:00/0000:00:01.1";
            let hops = [
                (root_port.to_owned(), "0x1022", "8.0 GT/s PCIe"),
                (format!("{root_port}/0000:01:00.0"), "0x1002", "8.0 GT/s PCIe"),
                (format!("{root_port}/0000:01:00.0/0000:02:00.0"), "0x1002", "32.0 GT/s PCIe"),
                (
                    format!("{root_port}/0000:01:00.0/0000:02:00.0/0000:03:00.0"),
                    "0x1002",
                    "32.0 GT/s PCIe",
                ),
            ];
            for (at, vendor, speed) in &hops {
                machine.file(&format!("{at}/vendor"), vendor);
                machine.file(&format!("{at}/current_link_speed"), speed);
            }
            let card = &hops[3].0;
            create_dir_all(machine.0.join("sys/bus/pci/devices")).unwrap();
            symlink(machine.0.join(card), machine.0.join("sys/bus/pci/devices/0000:03:00.0"))
                .unwrap();
            machine.file(&format!("{card}/mem_info_vram_total"), (16_304 * MIB).to_string());
            machine.file(&format!("{card}/mem_info_vram_used"), (5_000 * MIB).to_string());
            machine.file(&format!("{card}/mem_info_gtt_total"), (32_000 * MIB).to_string());
            machine.file(&format!("{card}/mem_info_gtt_used"), (100 * MIB).to_string());
            let nodes = "sys/class/kfd/kfd/topology/nodes";
            machine.file(
                &format!("{nodes}/0/properties"),
                "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\nlocation_id 0\n",
            );
            machine.file(&format!("{nodes}/0/gpu_id"), "0");
            machine.node("120001");
            machine.file("sys/class/kfd/kfd/proc/100/vram_4711", (3_000 * MIB).to_string());
            machine.file("sys/class/kfd/kfd/proc/200/vram_4711", (1_500 * MIB).to_string());
            machine.file("sys/class/kfd/kfd/proc/300/vram_4711", "0");
            machine.namespace(FIRST_PID_NAMESPACE);
            machine
        }

        fn file(&self, path: &str, text: impl AsRef<str>) {
            let path = self.0.join(path);
            create_dir_all(path.parent().unwrap()).unwrap();
            write(path, format!("{}\n", text.as_ref())).unwrap();
        }

        fn node(&self, version: &str) {
            let nodes = "sys/class/kfd/kfd/topology/nodes";
            let text = format!(
                "cpu_cores_count 0\nsimd_count 128\ngfx_target_version {version}\n\
                 vendor_id 4098\nlocation_id 768\ndomain 0\nunique_id 12345678901234567890"
            );
            self.file(&format!("{nodes}/1/properties"), text);
            self.file(&format!("{nodes}/1/gpu_id"), "4711");
        }

        fn namespace(&self, name: &str) {
            create_dir_all(self.0.join("proc/ns")).unwrap();
            let _ = std::fs::remove_file(self.0.join("proc/ns/pid"));
            symlink(name, self.0.join("proc/ns/pid")).unwrap();
        }

        fn trees(&self) -> Trees {
            Trees { sys: self.0.join("sys"), own: self.0.join("proc") }
        }
    }

    impl Drop for Machine {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_cards_are_read_from_the_compute_drivers_nodes() {
        let machine = Machine::new("nodes");
        let expected = AmdGpu { pci: CARD, gfx: Gfx(0x1201), gpu_id: 4711 };
        assert_eq!(machine.trees().gpus(), [expected]);
        for (version, gfx) in [("110501", 0x1151), ("90010", 0x90a), ("100306", 0x1036)] {
            machine.node(version);
            assert_eq!(machine.trees().gpus()[0].gfx, Gfx(gfx), "{version}");
        }
        let nowhere = Trees { sys: "/nonexistent".into(), own: "/nonexistent".into() };
        assert_eq!(nowhere.gpus(), []);
        assert!(nowhere.device_use(CARD, 1).is_none());
    }

    #[test]
    fn what_a_card_holds_is_this_processes_the_others_and_the_rest() {
        let machine = Machine::new("use");
        let seen = machine.trees().device_use(CARD, 100).unwrap().unwrap();
        assert_eq!((seen.total, seen.free), (16_304 * MIB, 11_304 * MIB));
        assert_eq!((seen.own, seen.reserved), (3_000 * MIB, 0));
        // 1500 MiB of a compute process and 500 MiB of a desktop.
        assert_eq!(seen.others_bytes(), 2_000 * MIB);
        assert!(seen.others.contains(&Process { pid: 200, bytes: Some(1_500 * MIB) }));
        // A process that has not opened the card.
        let new = machine.trees().device_use(CARD, 999).unwrap().unwrap();
        assert_eq!((new.own, new.others_bytes()), (0, 5_000 * MIB));
        // A card the compute driver does not know.
        std::fs::remove_dir_all(machine.0.join("sys/class/kfd")).unwrap();
        let refused = machine.trees().device_use(CARD, 100).unwrap().unwrap_err().to_string();
        assert!(refused.contains("0000:03:00.0"), "{refused}");
    }

    /// The process gave 3000 MiB back, which the kernel still wipes: they are free, and are
    /// counted so once they are wiped.
    #[test]
    fn what_a_process_gave_back_is_free_once_it_is_wiped() {
        let machine = Machine::new("wiped");
        let card = "sys/bus/pci/devices/0000:03:00.0";
        let used = |mib: u64| {
            machine.file(&format!("{card}/mem_info_vram_used"), (mib * MIB).to_string());
        };
        let look = || machine.trees().device_use(CARD, 100)?.ok();
        let long = Duration::from_secs(60);
        let freed = |nobodys: u64, given_back: u64| Known {
            nobodys: nobodys * MIB,
            given_back: given_back * MIB,
            last: Some(Instant::now()),
        };
        // The looks it takes until the card's memory falls to `to` at the third one.
        let settle = |before: Known, to: u64, within: Duration| {
            let mut looks = 0;
            let wiping = || {
                looks += 1;
                if looks == 3 {
                    used(to);
                }
                look()
            };
            (settled(wiping, before, within), looks)
        };
        assert_eq!(settle(freed(500, 0), 0, long), (Some((11_304 * MIB, 500 * MIB)), 1));
        machine.file("sys/class/kfd/kfd/proc/100/vram_4711", "0");
        let wiped = Some((14_304 * MIB, 500 * MIB));
        assert_eq!(settle(freed(500, 3_000), 2_000, long), (wiped, 3));
        // A desktop took 400 MiB meanwhile: what was given back is all wiped, the rest is its own.
        used(5_000);
        assert_eq!(settle(freed(100, 3_000), 2_000, long), (wiped, 3));
        // Memory allocated and freed between two looks: what the process holds did not fall.
        used(2_128);
        assert_eq!(settle(freed(500, 128), 2_000, long), (wiped, 3));
        // Growth that is not the process's is not waited for: it gave nothing back, or long ago.
        used(2_000);
        assert_eq!(settle(freed(100, 0), 0, long), (wiped, 1));
        assert_eq!(settle(freed(100, 3_000), 0, Duration::ZERO), (wiped, 1));
    }

    #[test]
    fn in_a_container_a_process_counts_its_own_open_files() {
        let machine = Machine::new("container");
        machine.namespace("pid:[4026533000]");
        create_dir_all(machine.0.join("proc/fd")).unwrap();
        let info = |client: u32, pci: &str, kib: u64| {
            format!(
                "pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t{client}\ndrm-pdev:\t{pci}\n\
                 drm-memory-vram:\t{kib} KiB\ndrm-memory-gtt: \t7 KiB"
            )
        };
        let files = [
            ("5", "/dev/dri/renderD128", info(1, "0000:03:00.0", 2_048)),
            // The same client again, another card's, and a file that is no card's.
            ("6", "/dev/dri/renderD128", info(1, "0000:03:00.0", 2_048)),
            ("7", "/dev/dri/renderD129", info(2, "0000:07:00.0", 4_096)),
            ("8", "/dev/null", info(3, "0000:03:00.0", 8_192)),
            ("9", "/dev/dri/card0", info(4, "0000:03:00.0", 1_024)),
        ];
        for (fd, to, text) in files {
            symlink(to, machine.0.join("proc/fd").join(fd)).unwrap();
            machine.file(&format!("proc/fdinfo/{fd}"), text);
        }
        // Process 100 of the container is not the host's.
        let seen = machine.trees().device_use(CARD, 100).unwrap().unwrap();
        assert_eq!((seen.own, seen.others_bytes()), (3 * MIB, 4_997 * MIB));
    }

    #[test]
    fn an_integrated_gpu_takes_the_systems_memory_where_that_is_more() {
        let machine = Machine::new("integrated");
        machine.node("110501");
        let seen = machine.trees().device_use(CARD, 100).unwrap().unwrap();
        assert_eq!((seen.total, seen.free), (32_000 * MIB, 31_900 * MIB));
    }

    #[test]
    fn the_link_is_the_one_of_the_cards_switch_to_the_slot() {
        let machine = Machine::new("link");
        let speed = |pci| {
            read_to_string(machine.trees().link_directory(pci).join("current_link_speed")).ok()
        };
        assert_eq!(speed(CARD).as_deref(), Some("8.0 GT/s PCIe\n"));
        assert!(machine.trees().link_directory(CARD).ends_with("0000:01:00.0"));
        // A device that is not there keeps its own path.
        let none = PciAddress { domain: 0, bus: 9, device: 0 };
        assert!(machine.trees().link_directory(none).ends_with("0000:09:00.0"));
        assert_eq!(speed(none), None);
    }
}
