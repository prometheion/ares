//! The headers the hub's table makes are those of the files.

use ares_gguf::Gguf;
use ares_hub::table;

#[test]
fn the_header_of_every_quant_is_a_model_of_the_size_of_its_files() {
    for model in table::models() {
        for quant in model.quants {
            let (header, bytes) = model.header(quant, false);
            let gguf = Gguf::hollow(&header, bytes).unwrap();
            let at = format!("{} {}", model.name, quant.name);
            assert_eq!(gguf.architecture(), Some(model.architecture), "{at}");
            // What the files hold besides their tensors is the tokenizer and their headers.
            let more = quant.bytes().checked_sub(gguf.tensors().iter().map(|t| t.size).sum());
            assert!(more.is_some_and(|more| more < 64 << 20), "{at}: {more:?}");
            match model.name {
                "qwen3.8-27b" => {
                    let config = ares_model::qwen35::Config::from_gguf(&gguf).expect(&at);
                    let weights = ares_model::qwen35::Weights::load(&gguf, &config).expect(&at);
                    assert_eq!((config.n_layer, config.n_embd), (64, 5120), "{at}");
                    // The smallest quants come without the block, and nothing else is missing.
                    let without = ["UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S"];
                    assert_eq!(weights.nextn.is_none(), without.contains(&quant.name), "{at}");
                    let n = if weights.nextn.is_some() { 866 } else { 851 };
                    assert_eq!(gguf.tensors().len(), n, "{at}");
                    // With the block a fetched drafter would bring, every quant has it.
                    let (header, bytes) = model.header(quant, true);
                    let gguf = Gguf::hollow(&header, bytes).unwrap();
                    let config = ares_model::qwen35::Config::from_gguf(&gguf).expect(&at);
                    let weights = ares_model::qwen35::Weights::load(&gguf, &config).expect(&at);
                    assert!(weights.nextn.is_some() && gguf.tensors().len() == 866, "{at}");
                }
                "qwen3.8-flash-next" => {
                    let config = ares_model::qwen4exp::Config::from_gguf(&gguf).expect(&at);
                    ares_model::qwen4exp::Weights::load(&gguf, &config).expect(&at);
                    assert_eq!((config.n_layer, config.experts().count), (48, 512), "{at}");
                    assert_eq!(gguf.tensors().len(), 1224, "{at}");
                }
                "qwen4-35b-a3b" => {
                    // Every quant carries the MTP block as layer 40, and the products that read
                    // one input merged: 912 tensors where the split layout would have 1063.
                    let config = ares_model::qwen4exp::Config::from_gguf(&gguf).expect(&at);
                    ares_model::qwen4exp::Weights::load(&gguf, &config).expect(&at);
                    ares_model::qwen4exp::MtpWeights::load(&gguf, &config).expect(&at);
                    let shape = (config.n_layer, config.n_nextn, config.experts().count);
                    assert_eq!(shape, (40, 1, 256), "{at}");
                    assert_eq!((config.n_embd, config.n_ctx), (2048, 1 << 20), "{at}");
                    assert_eq!(gguf.tensors().len(), 912, "{at}");
                }
                "mistral-5-nano" => {
                    let config = ares_model::nemochonk::Config::from_gguf(&gguf).expect(&at);
                    ares_model::nemochonk::Weights::load(&gguf, &config).expect(&at);
                    assert!(config.block.is_none(), "{at}: no quant holds the MTP block");
                    let shape = (config.n_layer(), config.n_embd, config.n_vocab, config.n_ctx);
                    assert_eq!(shape, (40, 3072, 262_144, 1 << 20), "{at}");
                    assert_eq!(gguf.tensors().len(), 1048, "{at}");
                }
                _ => {
                    let config = ares_model::muse_glimmer::Config::from_gguf(&gguf).expect(&at);
                    ares_model::muse_glimmer::Weights::load(&gguf, &config).expect(&at);
                    assert_eq!(
                        (config.n_layer, config.n_embd, config.n_ff),
                        (52, 6656, 19968),
                        "{at}"
                    );
                    assert_eq!((config.n_vocab, config.n_ctx), (202048, 1 << 20), "{at}");
                    assert_eq!(gguf.tensors().len(), 731, "{at}");
                }
            }
        }
    }
}
