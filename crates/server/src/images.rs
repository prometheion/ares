//! Images in requests: the embedded image of a content part (a `data:` URL,
//! or base64 alone as llama-server takes it) decoded to RGB pixels for the
//! model ([`ares_api::Image`]).
//!
//! JPEG, PNG, GIF (its first frame), WebP and BMP are read. Like llama.cpp's
//! `stb_image`, the decoder drops an alpha channel and applies no EXIF
//! orientation or colour profile; 16-bit channels are rounded to 8. Fetching an
//! image from a remote URL is not built: such a part is refused with a 400 that
//! says to send the image itself.
//!
//! Limits: the request body's own (64 MiB), an image of at most [`MAX_SIDE`]
//! pixels a side and [`MAX_PIXELS`] pixels read from its header before
//! anything is decoded, and per request at most [`MAX_IMAGES`] images taking
//! [`MAX_DECODED_BYTES`] of RGB pixels together. How many rows an image becomes
//! is the model's business (its projector resizes it, `--image-max-tokens`).
//!
//! An image is decoded in a process of its own, as a PDF is read (`reader`):
//! the decoders panic on some damaged files, and the release build ends the
//! process on a panic.
//!
//! Video is not read, and a video part is refused by name ([`NO_VIDEO`]).

use std::io::{Read, Write};
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::Duration;

use ares_api::Image;

use crate::error::ApiError;
use crate::reader;

/// The most pixels on a side of an image a request may send.
pub const MAX_SIDE: u32 = 16384;
/// The most pixels of an image a request may send: a 64-megapixel photo.
pub const MAX_PIXELS: u64 = 64 << 20;
/// The most images one request may carry.
pub const MAX_IMAGES: usize = 64;
/// The most decoded RGB bytes all images of one request may take together.
pub const MAX_DECODED_BYTES: u64 = 256 << 20;

/// Why a video part (`video_url` or `input_video`, as llama-server names them) is refused.
/// Muse Glimmer reads video: its chat template writes `<|video|>` for such a part, and
/// llama.cpp's `mtmd` puts the frames there between `<|vid_start|>` and `<|vid_end|>`, each
/// with its time and its patches pooled. But the frames would have to be decoded from the
/// video's file, and no video decoder under a licence this server takes code under (MIT, BSD
/// or Apache-2.0) is part of it: llama.cpp decodes video with ffmpeg, which is LGPL or GPL.
pub const NO_VIDEO: &str = "video input is not supported: its frames would have to be decoded, \
                            and this server has no video decoder under a licence it may use \
                            (llama.cpp decodes video with ffmpeg, which is LGPL or GPL); send \
                            frames of it as images, which the model reads as pictures one by one";

/// The image budget of one request, charged as each image is decoded.
#[derive(Debug, Default)]
pub(crate) struct ImageBudget {
    images: usize,
    bytes: u64,
}

impl ImageBudget {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Decodes the image of a URL of a content part, refusing it before
    /// decoding when the request's count or decoded-byte budget is exhausted.
    pub(crate) fn read_url(&mut self, at: &str, url: &str) -> Result<Decoded, ApiError> {
        if self.images >= MAX_IMAGES {
            return Err(ApiError::invalid_param(
                at,
                format!("{at}: a request reads at most {MAX_IMAGES} images"),
            ));
        }
        let data = url_data(at, url)?;
        let refuse = |message: String| ApiError::invalid_param(at, format!("{at}: {message}"));
        let bytes = crate::base64::decode_lenient(data)
            .ok_or_else(|| refuse("the image's base64 does not decode".into()))?;
        let left = MAX_DECODED_BYTES.saturating_sub(self.bytes);
        let decoded = decode_apart(&bytes, left).map_err(refuse)?;
        self.images += 1;
        self.bytes += decoded.pixels.len() as u64;
        Ok(decoded)
    }
}

/// The pixels of an image a part of a request names, decoded.
#[derive(Debug)]
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Decoded {
    /// The image at byte `at` of a message's text.
    pub fn at(self, at: usize) -> Image {
        Image { at, width: self.width, height: self.height, pixels: Arc::new(self.pixels) }
    }
}

/// The data of an image URL of a content part (`image_url.url`, `input_image`'s
/// `image_url`): a `data:image/...;base64,` URL, or base64 alone. `at` names
/// the part in an error.
fn url_data<'a>(at: &str, url: &'a str) -> Result<&'a str, ApiError> {
    let refuse = |message: String| ApiError::invalid_param(at, format!("{at}: {message}"));
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(refuse(
            "images are not fetched from URLs: send the image itself, as a data URL \
             (data:image/png;base64,...)"
                .into(),
        ));
    }
    match url.strip_prefix("data:") {
        Some(rest) => {
            let Some((head, data)) = rest.split_once(',') else {
                return Err(refuse("a data URL without a ',' before its data".into()));
            };
            if !head.starts_with("image/") {
                return Err(refuse(format!(
                    "a data URL of the type '{}' is not an image",
                    head.split(';').next().unwrap_or(head)
                )));
            }
            if !head.ends_with(";base64") {
                return Err(refuse("a data URL of an image must be base64 (;base64,)".into()));
            }
            Ok(data)
        }
        None if url.contains("://") => Err(refuse(format!(
            "'{}' URLs are not read: send the image as a data URL",
            url.split("://").next().unwrap_or(url)
        ))),
        None => Ok(url),
    }
}

/// The variable of the environment that starts the server's image as the
/// reader of an image ([`serve_reader`]) instead of a server. Its value is how
/// many bytes of decoded pixels the request may still take.
pub const READER: &str = "ARES_READ_IMAGE";

/// The reader of an image, in the process the server started for it
/// ([`READER`]): the file on standard input, and on standard output
/// `ok <width> <height>` and the RGB pixels, or `no` and the reason, on the
/// line after. A panic or an abort of a decoder ends this process and nothing
/// else, and leaves no core dump.
pub fn serve_reader(left: &str) -> ExitCode {
    if let Err(error) = reader::bound() {
        eprintln!("the reader cannot be bounded: {error}");
        return ExitCode::from(2);
    }
    let Ok(left) = left.parse() else {
        eprintln!("{READER}={left}: not a number of bytes");
        return ExitCode::from(2);
    };
    let mut bytes = Vec::new();
    if let Err(error) = std::io::stdin().lock().read_to_end(&mut bytes) {
        eprintln!("the image could not be read from standard input: {error}");
        return ExitCode::from(2);
    }
    let (head, pixels) = match decode_within(&bytes, left) {
        Ok(image) => (format!("ok {} {}\n", image.width, image.height), image.pixels),
        Err(why) => ("no\n".to_owned(), why.into_bytes()),
    };
    let mut out = std::io::stdout().lock();
    let written = out.write_all(head.as_bytes()).and_then(|()| out.write_all(&pixels));
    if written.and_then(|()| out.flush()).is_err() {
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

/// [`decode_within`] in a process of its own: the program
/// [`reader::read_files_with`] names, started with [`READER`]. A reader that
/// fails or takes too long refuses the image; the request ends with a 400 and
/// the server runs on.
fn decode_apart(bytes: &[u8], max_bytes: u64) -> Result<Decoded, String> {
    let Some(program) = reader::program() else {
        if cfg!(test) {
            // The unit tests of this crate have no `ares` binary to start.
            return decode_within(bytes, max_bytes);
        }
        return Err("this server reads no images".into());
    };
    let mut command = Command::new(program);
    command.env(READER, max_bytes.to_string());
    decode_with(command, reader::PATIENCE, bytes, max_bytes)
}

/// Runs `command` as the reader of the image `bytes` ([`serve_reader`]),
/// stopped after `patience`.
fn decode_with(
    command: Command,
    patience: Duration,
    bytes: &[u8],
    max_bytes: u64,
) -> Result<Decoded, String> {
    let unreadable = |why: String| format!("the image cannot be read ({why})");
    let failed = |why: &str| unreadable(reader::failed("an image", &why));
    let mut answer = reader::run(command, patience, "an image", bytes).map_err(unreadable)?;
    let end = answer.iter().position(|&b| b == b'\n').ok_or_else(|| failed("no answer"))?;
    let head = String::from_utf8_lossy(&answer[..end]).into_owned();
    answer.drain(..=end);
    if head == "no" {
        return Err(String::from_utf8_lossy(&answer).into_owned());
    }
    let sides = head.strip_prefix("ok ").and_then(|sides| {
        let (width, height) = sides.split_once(' ')?;
        Some((width.parse::<u32>().ok()?, height.parse::<u32>().ok()?))
    });
    let bytes = answer.len() as u64;
    match sides {
        Some((width, height))
            if bytes <= max_bytes
                && u128::from(bytes) == u128::from(width) * u128::from(height) * 3 =>
        {
            Ok(Decoded { width, height, pixels: answer })
        }
        _ => Err(failed(&format!("its answer begins '{head}' and has {bytes} bytes"))),
    }
}

/// Decodes the bytes of an image file to RGB pixels, three bytes a pixel,
/// refusing an image whose decoded RGB pixels would exceed `max_bytes`.
fn decode_within(bytes: &[u8], max_bytes: u64) -> Result<Decoded, String> {
    use image::{ImageDecoder, ImageReader};
    let reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("the image cannot be read: {e}"))?;
    if reader.format().is_none() {
        return Err("the image is not of a format that is read (JPEG, PNG, GIF, WebP, BMP)".into());
    }
    let (width, height) =
        reader.into_dimensions().map_err(|e| format!("the image cannot be read: {e}"))?;
    if width == 0 || height == 0 {
        return Err("the image has no pixels".into());
    }
    if width > MAX_SIDE || height > MAX_SIDE || u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(format!(
            "the image is {width} x {height} pixels; at most {MAX_SIDE} a side and {} \
             megapixels are read",
            MAX_PIXELS >> 20
        ));
    }
    let needed = u64::from(width) * u64::from(height) * 3;
    if needed > max_bytes {
        return Err(format!(
            "the image is {width} x {height} pixels ({:.1} MiB of RGB); the request has {:.1} \
             MiB of decoded image budget left",
            needed as f64 / (1 << 20) as f64,
            max_bytes as f64 / (1 << 20) as f64
        ));
    }
    let limits_with = |max_alloc: u64| {
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_SIDE);
        limits.max_image_height = Some(MAX_SIDE);
        limits.max_alloc = Some(max_alloc);
        limits
    };
    let mut probe = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("the image cannot be read: {e}"))?;
    probe.limits(limits_with(max_bytes));
    let probe_decoder =
        probe.into_decoder().map_err(|e| format!("the image does not decode: {e}"))?;
    let color = probe_decoder.color_type();
    let decoded_bytes = probe_decoder.total_bytes();
    drop(probe_decoder);
    // Converting to RGB8 copies the image unless the decoder already gives
    // RGB8, so the decoder's pixels and the RGB copy both have to fit in the
    // remaining budget.
    let extra = if color == image::ColorType::Rgb8 { 0 } else { needed };
    if decoded_bytes.saturating_add(extra) > max_bytes {
        return Err(format!(
            "the image is {width} x {height} pixels ({:.1} MiB as {color:?} pixels plus {:.1} \
             MiB of RGB); the request has {:.1} MiB of decoded image budget left",
            decoded_bytes as f64 / (1 << 20) as f64,
            needed as f64 / (1 << 20) as f64,
            max_bytes as f64 / (1 << 20) as f64
        ));
    }
    let mut limits = limits_with(max_bytes - extra);
    let mut reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("the image cannot be read: {e}"))?;
    reader.limits(limits.clone());
    let mut decoder =
        reader.into_decoder().map_err(|e| format!("the image does not decode: {e}"))?;
    limits.reserve(decoded_bytes).map_err(|e| format!("the image does not decode: {e}"))?;
    decoder.set_limits(limits).map_err(|e| format!("the image does not decode: {e}"))?;
    let decoded = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("the image does not decode: {e}"))?;
    let rgb = decoded.into_rgb8();
    Ok(Decoded { width: rgb.width(), height: rgb.height(), pixels: rgb.into_raw() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG of 3 x 2 pixels, red, green, blue / white, black, gray, with an
    /// alpha channel that the decoder drops.
    fn png() -> Vec<u8> {
        let pixels: Vec<u8> = [
            [255, 0, 0, 255],
            [0, 255, 0, 128],
            [0, 0, 255, 0],
            [255, 255, 255, 255],
            [0, 0, 0, 255],
            [128, 128, 128, 255],
        ]
        .concat();
        let mut bytes = Vec::new();
        image::RgbaImage::from_raw(3, 2, pixels)
            .unwrap()
            .write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)
            .unwrap();
        bytes
    }

    fn encode64(bytes: &[u8]) -> String {
        let mut out = String::new();
        crate::base64::encode(bytes, &mut out);
        out
    }

    #[test]
    fn a_data_url_of_a_png_becomes_its_rgb_pixels() {
        let url = format!("data:image/png;base64,{}", encode64(&png()));
        let image =
            ImageBudget::new().read_url("messages[0].content[1].image_url", &url).ok().unwrap();
        assert_eq!((image.width, image.height), (3, 2));
        assert_eq!(&image.pixels[..9], &[255, 0, 0, 0, 255, 0, 0, 0, 255]);
        assert_eq!(&image.pixels[9..], &[255, 255, 255, 0, 0, 0, 128, 128, 128]);
        // Base64 alone, as llama-server takes it.
        assert!(ImageBudget::new().read_url("x", &encode64(&png())).is_ok());
    }

    #[test]
    fn remote_urls_other_types_and_damaged_images_are_refused_by_name() {
        let said = |url: &str| match ImageBudget::new()
            .read_url("messages[0].content[1].image_url", url)
        {
            Ok(_) => panic!("{url} was taken"),
            Err(error) => error.message,
        };
        assert!(said("https://example.com/cat.png").contains("data URL"));
        assert!(said("file:///etc/passwd").contains("'file' URLs"));
        assert!(said("data:text/plain;base64,aGk=").contains("not an image"));
        assert!(said("data:image/png,rawbytes").contains("base64"));
        assert!(said("data:image/png;base64,aGVsbG8=").contains("not of a format"));
        let mut cut = png();
        cut.truncate(cut.len() - 20);
        assert!(said(&format!("data:image/png;base64,{}", encode64(&cut))).contains("decode"));
    }

    #[test]
    fn the_image_budget_refuses_by_count_and_decoded_bytes() {
        let url = format!("data:image/png;base64,{}", encode64(&png()));
        let mut budget = ImageBudget::new();
        for _ in 0..MAX_IMAGES {
            assert!(budget.read_url("image_url", &url).is_ok());
        }
        let error = budget.read_url("image_url", &url).unwrap_err();
        assert!(error.message.contains("at most 64 images"), "{}", error.message);

        let mut nearly_full = ImageBudget { images: 0, bytes: MAX_DECODED_BYTES - 2 };
        let error = nearly_full.read_url("image_url", &url).unwrap_err();
        assert!(error.message.contains("image budget"), "{}", error.message);
    }

    #[test]
    fn the_image_budget_is_shared_after_an_image_is_read() {
        let url = format!("data:image/png;base64,{}", encode64(&png()));
        // The PNG is 3 x 2 RGBA pixels: 24 decoder bytes plus an 18-byte RGB
        // copy, while only its 18 RGB bytes stay charged.
        let mut budget = ImageBudget { images: 0, bytes: MAX_DECODED_BYTES - 42 };
        assert!(budget.read_url("first", &url).is_ok());
        let error = budget.read_url("second", &url).unwrap_err();
        assert!(error.message.contains("image budget"), "{}", error.message);
    }

    #[test]
    fn the_decoders_pixels_and_rgb_copy_share_the_budget() {
        let image = image::DynamicImage::ImageRgba16(
            image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::from_raw(
                10,
                10,
                vec![0; 10 * 10 * 4],
            )
            .unwrap(),
        );
        let mut bytes = Vec::new();
        image.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).unwrap();
        // 10 x 10 RGBA16 is 800 decoder bytes plus 300 bytes of RGB.
        let error = decode_within(&bytes, 1099).unwrap_err();
        assert!(error.contains("image budget"), "{error}");
        assert!(decode_within(&bytes, 1100).is_ok(), "1100 bytes fit exactly");
    }

    /// A reader that is the shell running `script`, with the image on its standard input.
    fn shell(script: &str) -> Command {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        command
    }

    #[test]
    fn a_reader_gives_the_pixels_or_its_reason() {
        let patience = Duration::from_secs(30);
        // Two pixels, one of whose bytes is a line break.
        let script = "test \"$(cat)\" = file && printf 'ok 2 1\nab\ndef'";
        let image = decode_with(shell(script), patience, b"file", 6).unwrap();
        assert_eq!((image.width, image.height, &image.pixels[..]), (2, 1, &b"ab\ndef"[..]));
        let refusal = "cat >/dev/null; printf 'no\nthe image has no pixels'";
        let refused = decode_with(shell(refusal), patience, b"file", 6);
        assert_eq!(refused.unwrap_err(), "the image has no pixels");
    }

    #[test]
    fn a_reader_that_fails_or_hangs_refuses_the_image() {
        for script in [
            "ulimit -c 0; cat >/dev/null; kill -ABRT $$",
            "cat >/dev/null; exit 101",
            "cat >/dev/null",
            "cat >/dev/null; printf 'maybe\nx'",
            // Fewer pixels than it says, and more than the request may take.
            "cat >/dev/null; printf 'ok 2 1\nabc'",
            "cat >/dev/null; printf 'ok 3 1\nabcdefghi'",
        ] {
            let refused = decode_with(shell(script), Duration::from_secs(30), b"file", 6);
            assert_eq!(
                refused.unwrap_err(),
                "the image cannot be read (the reader failed on it)",
                "{script}"
            );
        }
        let slow = decode_with(shell("exec sleep 30"), Duration::from_millis(200), b"file", 6);
        assert!(slow.unwrap_err().contains("took longer than 0.2 seconds"));
    }
}
