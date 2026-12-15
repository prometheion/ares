//! Models and drafters by name: the table of what Ares can fetch and from where ([`table`]), the
//! client that fetches it ([`client`]), the directory it is kept in ([`dir`]) and the download
//! itself ([`fetch()`]).
//!
//! The crate knows nothing of devices and starts nothing by itself: whoever holds a [`Hub`] can
//! fetch, and only the server's loader and `ares setup` are handed one. What is fetched is checked
//! against the table before it has its name, so a load never sees a file that was not.

pub mod client;
pub mod dir;
pub mod fetch;
mod part;
pub mod table;

pub use client::Hub;
pub use dir::{Dir, Kept};
pub use fetch::{FetchError, Progress, fetch};
pub use table::{File, Named, Quant, Single, Source, Table, TableChoice};
