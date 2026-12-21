//! What a driver reports of the faults that lost a device (`VK_EXT_device_fault`), and the
//! text the error and the log carry.
//!
//! The fields read and the order they are printed in follow llama.cpp's
//! `ggml_vk_print_device_fault_info` (<https://github.com/ggml-org/llama.cpp>,
//! ggml/src/ggml-vulkan/ggml-vulkan.cpp at commit 075e6c75d97b12089026c8cfa78256ae3ba183da,
//! MIT): the description, the address faults (type, address, precision) and the vendor faults
//! (description, code, data). The vendor's binary crash dump is not read: nothing decodes it.

use std::collections::BTreeMap;
use std::ffi::c_char;
use std::fmt;

use ares_core::units::Bytes;
use ash::vk;

/// What the driver reported of one fault of a lost device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceFault {
    /// The driver's description of the fault, which may be empty.
    pub description: String,
    pub addresses: Vec<FaultAddress>,
    pub vendor: Vec<VendorFault>,
}

/// An address the device faulted at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultAddress {
    /// `VkDeviceFaultAddressTypeEXT`, raw.
    pub kind: i32,
    pub address: u64,
    /// A power of two: the fault lies within the `precision` bytes that hold `address`; 0 or 1:
    /// the address is exact.
    pub precision: u64,
    /// For a read or a write of an invalid address: the device buffer of this process that
    /// holds `address`, as (start, bytes), if any.
    pub buffer: Option<(u64, u64)>,
}

/// A fault the driver describes in its own words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VendorFault {
    pub description: String,
    pub code: u64,
    pub data: u64,
}

/// What the driver reported of the fault of a lost device (`VK_EXT_device_fault`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FaultReport {
    /// The device does not report faults (no `VK_EXT_device_fault`, or its driver is not safe
    /// to ask).
    Unavailable,
    /// The driver reported nothing.
    Empty,
    /// `vkGetDeviceFaultInfoEXT` failed: its result code.
    Unreadable(String),
    Report(DeviceFault),
}

impl fmt::Display for FaultReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FaultReport::Unavailable => {
                f.write_str("no fault report (the device does not report faults)")
            }
            FaultReport::Empty => f.write_str("the driver's fault report is empty"),
            FaultReport::Unreadable(code) => write!(
                f,
                "the driver's fault report could not be read (vkGetDeviceFaultInfoEXT: {code})"
            ),
            FaultReport::Report(fault) => write!(f, "the driver's fault report: {fault}"),
        }
    }
}

impl fmt::Display for DeviceFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts = Vec::new();
        if !self.description.is_empty() {
            parts.push(format!("\"{}\"", self.description));
        }
        let join = |items: Vec<String>| items.join(", ");
        if !self.addresses.is_empty() {
            let addresses = self.addresses.iter().map(ToString::to_string).collect();
            parts.push(format!("address faults: {}", join(addresses)));
        }
        if !self.vendor.is_empty() {
            let vendor = self.vendor.iter().map(ToString::to_string).collect();
            parts.push(format!("vendor faults: {}", join(vendor)));
        }
        f.write_str(&parts.join("; "))
    }
}

/// The name of a `VkDeviceFaultAddressTypeEXT` by its raw value.
fn kind_name(kind: i32) -> String {
    match kind {
        0 => "a fault without an address type".into(),
        1 => "a read of an invalid address".into(),
        2 => "a write to an invalid address".into(),
        3 => "a jump to an invalid address".into(),
        4 => "an unknown instruction pointer".into(),
        5 => "an invalid instruction pointer".into(),
        6 => "the instruction pointer of the fault".into(),
        n => format!("an address of type {n}"),
    }
}

impl fmt::Display for FaultAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at {:#x}", kind_name(self.kind), self.address)?;
        if self.precision > 1 {
            let low = self.address & !(self.precision - 1);
            write!(f, " (within {low:#x}..={:#x})", low.saturating_add(self.precision - 1))?;
        }
        if is_access(self.kind) {
            match self.buffer {
                Some((start, bytes)) => write!(
                    f,
                    ", inside a buffer of {} at {start:#x} (offset {:#x})",
                    Bytes(bytes),
                    self.address - start
                )?,
                None => f.write_str(", in no buffer of the device layer")?,
            }
        }
        Ok(())
    }
}

impl fmt::Display for VendorFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "\"{}\" code {:#x} data {:#x}", self.description, self.code, self.data)
    }
}

/// Whether a fault of this type is a read or a write, which a buffer of ours can hold the
/// address of.
fn is_access(kind: i32) -> bool {
    kind == vk::DeviceFaultAddressTypeEXT::READ_INVALID.as_raw()
        || kind == vk::DeviceFaultAddressTypeEXT::WRITE_INVALID.as_raw()
}

/// The text of a C string in a fixed array: up to the first NUL, or all of it where there is
/// none.
pub(crate) fn text(chars: &[c_char]) -> String {
    let bytes: Vec<u8> = chars.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The buffer of `buffers` (start address to buffer and bytes) that holds `address`, as
/// (start, bytes).
pub(crate) fn buffer_of(
    buffers: &BTreeMap<u64, (vk::Buffer, u64)>,
    address: u64,
) -> Option<(u64, u64)> {
    let (start, (_, len)) = buffers.range(..=address).next_back()?;
    (address - start < *len).then_some((*start, *len))
}

/// The report of what the driver returned. `buffer_of` finds the buffer that holds the address
/// of a read or a write; it is asked for no other fault.
pub(crate) fn from_raw(
    description: &[c_char],
    addresses: &[vk::DeviceFaultAddressInfoEXT],
    vendor: &[vk::DeviceFaultVendorInfoEXT],
    buffer_of: impl Fn(u64) -> Option<(u64, u64)>,
) -> FaultReport {
    let description = text(description);
    if description.is_empty() && addresses.is_empty() && vendor.is_empty() {
        return FaultReport::Empty;
    }
    FaultReport::Report(DeviceFault {
        description,
        addresses: addresses
            .iter()
            .map(|a| {
                let kind = a.address_type.as_raw();
                FaultAddress {
                    kind,
                    address: a.reported_address,
                    precision: a.address_precision,
                    buffer: if is_access(kind) { buffer_of(a.reported_address) } else { None },
                }
            })
            .collect(),
        vendor: vendor
            .iter()
            .map(|v| VendorFault {
                description: text(&v.description),
                code: v.vendor_fault_code,
                data: v.vendor_fault_data,
            })
            .collect(),
    })
}

/// Asks the driver what it knows of the fault that lost the device.
pub(crate) fn query(
    device: &ash::ext::device_fault::Device,
    buffer_of: impl Fn(u64) -> Option<(u64, u64)>,
) -> FaultReport {
    let get = device.fp().get_device_fault_info_ext;
    let handle = device.device();
    let mut counts = vk::DeviceFaultCountsEXT::default();
    // SAFETY: `handle` is a live device that enabled the extension; a null info asks for the
    // counts only, which are written to `counts`.
    let result = unsafe { get(handle, &mut counts, std::ptr::null_mut()) };
    if result != vk::Result::SUCCESS {
        return FaultReport::Unreadable(format!("{result:?}"));
    }
    let mut addresses =
        vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vendor =
        vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    // The vendor's binary dump is not read.
    counts.vendor_binary_size = 0;
    let mut info = vk::DeviceFaultInfoEXT::default();
    if !addresses.is_empty() {
        info.p_address_infos = addresses.as_mut_ptr();
    }
    if !vendor.is_empty() {
        info.p_vendor_infos = vendor.as_mut_ptr();
    }
    // SAFETY: the arrays hold the number of entries the driver counted (`counts`), which it
    // fills; the binary data is not asked for (null, size 0). Both arrays outlive the call.
    let result = unsafe { get(handle, &mut counts, &mut info) };
    // The driver may have found fewer faults than it counted.
    addresses.truncate(counts.address_info_count as usize);
    vendor.truncate(counts.vendor_info_count as usize);
    match result {
        vk::Result::SUCCESS | vk::Result::INCOMPLETE => {
            from_raw(&info.description, &addresses, &vendor, buffer_of)
        }
        other => FaultReport::Unreadable(format!("{other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(text: &str) -> Vec<c_char> {
        text.bytes().map(|b| b as c_char).chain(std::iter::once(0)).collect()
    }

    fn address(
        kind: vk::DeviceFaultAddressTypeEXT,
        at: u64,
        precision: u64,
    ) -> vk::DeviceFaultAddressInfoEXT {
        vk::DeviceFaultAddressInfoEXT {
            address_type: kind,
            reported_address: at,
            address_precision: precision,
        }
    }

    fn vendor(text: &str, code: u64, data: u64) -> vk::DeviceFaultVendorInfoEXT {
        let mut v = vk::DeviceFaultVendorInfoEXT::default();
        v.description[..text.len() + 1].copy_from_slice(&chars(text));
        v.vendor_fault_code = code;
        v.vendor_fault_data = data;
        v
    }

    fn report(
        description: &str,
        addresses: &[vk::DeviceFaultAddressInfoEXT],
        vendors: &[vk::DeviceFaultVendorInfoEXT],
        buffers: &BTreeMap<u64, (vk::Buffer, u64)>,
    ) -> FaultReport {
        from_raw(&chars(description), addresses, vendors, |a| buffer_of(buffers, a))
    }

    /// The text of a lost device's fault: the description, the addresses with their types and
    /// precision, and the vendor's code and data.
    #[test]
    fn a_fault_is_written_with_its_addresses_and_the_vendors_words() {
        let found = report(
            "VM fault in a shader",
            &[
                address(vk::DeviceFaultAddressTypeEXT::WRITE_INVALID, 0x7f00_1234_5678, 0x1000),
                address(vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_FAULT, 0x10_0200, 0),
            ],
            &[vendor("GCVM_L2_PROTECTION_FAULT", 0x1f, 0x12)],
            &BTreeMap::new(),
        );
        assert_eq!(
            found.to_string(),
            "the driver's fault report: \"VM fault in a shader\"; address faults: a write to an \
             invalid address at 0x7f0012345678 (within 0x7f0012345000..=0x7f0012345fff), in no \
             buffer of the device layer, the instruction pointer of the fault at 0x100200; \
             vendor faults: \"GCVM_L2_PROTECTION_FAULT\" code 0x1f data 0x12"
        );
    }

    /// An address inside a buffer the device layer made says which and where.
    #[test]
    fn a_read_inside_one_of_our_buffers_names_the_buffer_and_the_offset() {
        let start = 0x7f00_0000_0000u64;
        let mut buffers = BTreeMap::new();
        buffers.insert(start, (vk::Buffer::null(), 2 << 20));
        buffers.insert(start + (4 << 20), (vk::Buffer::null(), 4096));
        let found = report(
            "",
            &[address(vk::DeviceFaultAddressTypeEXT::READ_INVALID, start + 0x10_1000, 1)],
            &[],
            &buffers,
        );
        assert_eq!(
            found.to_string(),
            "the driver's fault report: address faults: a read of an invalid address at \
             0x7f0000101000, inside a buffer of 2.0 MiB at 0x7f0000000000 (offset 0x101000)"
        );
        // Past the end of the buffer before it, and before every buffer.
        assert_eq!(buffer_of(&buffers, start + (2 << 20)), None);
        assert_eq!(buffer_of(&buffers, start - 1), None);
        assert_eq!(buffer_of(&buffers, start + (4 << 20) + 4095), Some((start + (4 << 20), 4096)));
    }

    /// Only a read or a write is looked up in the buffers; the others say nothing of them.
    #[test]
    fn only_reads_and_writes_are_placed_in_buffers() {
        let asked = std::cell::RefCell::new(Vec::new());
        let found = from_raw(
            &chars(""),
            &[
                address(vk::DeviceFaultAddressTypeEXT::EXECUTE_INVALID, 0x10, 0),
                address(vk::DeviceFaultAddressTypeEXT::WRITE_INVALID, 0x20, 0),
                address(vk::DeviceFaultAddressTypeEXT::from_raw(9), 0x30, 1),
            ],
            &[],
            |a| {
                asked.borrow_mut().push(a);
                None
            },
        );
        assert_eq!(*asked.borrow(), [0x20]);
        assert_eq!(
            found.to_string(),
            "the driver's fault report: address faults: a jump to an invalid address at 0x10, a \
             write to an invalid address at 0x20, in no buffer of the device layer, an address \
             of type 9 at 0x30"
        );
    }

    #[test]
    fn a_precision_of_none_or_one_is_exact() {
        for precision in [0, 1] {
            let found = report(
                "",
                &[address(vk::DeviceFaultAddressTypeEXT::EXECUTE_INVALID, 0x1234, precision)],
                &[],
                &BTreeMap::new(),
            );
            assert_eq!(
                found.to_string(),
                "the driver's fault report: address faults: a jump to an invalid address at 0x1234"
            );
        }
    }

    #[test]
    fn nothing_reported_is_empty_and_a_description_without_nul_is_read_whole() {
        assert_eq!(report("", &[], &[], &BTreeMap::new()), FaultReport::Empty);
        let full: Vec<c_char> = vec![b'x' as c_char; 256];
        let FaultReport::Report(fault) = from_raw(&full, &[], &[], |_| None) else {
            panic!("a description alone is a report");
        };
        assert_eq!(fault.description, "x".repeat(256));
        // A description alone prints with no empty part.
        assert_eq!(
            report("device lost", &[], &[], &BTreeMap::new()).to_string(),
            "the driver's fault report: \"device lost\""
        );
    }

    #[test]
    fn each_kind_of_report_has_its_text() {
        assert_eq!(
            FaultReport::Unavailable.to_string(),
            "no fault report (the device does not report faults)"
        );
        assert_eq!(FaultReport::Empty.to_string(), "the driver's fault report is empty");
        assert_eq!(
            FaultReport::Unreadable("ERROR_OUT_OF_HOST_MEMORY".into()).to_string(),
            "the driver's fault report could not be read (vkGetDeviceFaultInfoEXT: \
             ERROR_OUT_OF_HOST_MEMORY)"
        );
        for (kind, name) in [
            (0, "a fault without an address type"),
            (1, "a read of an invalid address"),
            (2, "a write to an invalid address"),
            (3, "a jump to an invalid address"),
            (4, "an unknown instruction pointer"),
            (5, "an invalid instruction pointer"),
            (6, "the instruction pointer of the fault"),
            (7, "an address of type 7"),
        ] {
            assert_eq!(kind_name(kind), name);
        }
    }
}
