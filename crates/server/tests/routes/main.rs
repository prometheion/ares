//! The server's route and API suites over the scripted engine and the host runtime.

#[path = "../common/mod.rs"]
mod common;

mod access;
mod basics;
mod defaults;
mod documents;
mod http;
mod image_reader;
mod lora;
mod messages;
mod one_model;
mod priority;
mod reasoning;
mod request_fault;
mod responses;
mod sampling;
mod structured;
mod tools;
mod webui;
