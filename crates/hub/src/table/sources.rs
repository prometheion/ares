//! Written by tools/hub-table.py from what Hugging Face answered: do not edit. Every path, size
//! and sha256 is the API's at the revision named beside it.

use super::{File, Licence, Named, Norm, Quant, Single, Source};

#[rustfmt::skip]
pub(super) static MODELS: &[Named] = &[
    Named {
        name: "qwen3.8-27b",
        title: "Qwen3.8 27B",
        architecture: "qwen35",
        licence: Licence {
            name: "Apache-2.0",
            link: "https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE",
        },
        source: Source {
            repository: "unsloth/Qwen3.8-27B-GGUF",
            revision: "4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
        },
        quants: &[
            Quant {
                name: "UD-IQ1_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ1_S.gguf",
                        bytes: 6192222208,
                        sha256: "3895b6eaa91e705c06ad1938d16c22e86f073c6a67df86260a1da79be3d1f887",
                    },
                ],
            },
            Quant {
                name: "UD-IQ1_M",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ1_M.gguf",
                        bytes: 6729166848,
                        sha256: "1b5165a7149ea51e683c8eaf23372188ad9fc9d1a795386f7a1b558acf847dc6",
                    },
                ],
            },
            Quant {
                name: "UD-IQ2_XXS",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ2_XXS.gguf",
                        bytes: 7206043648,
                        sha256: "f51f7340110329e897623338c9458544a88a76bfbc360808c847b8d8d0277a6c",
                    },
                ],
            },
            Quant {
                name: "UD-IQ2_XS",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ2_XS.gguf",
                        bytes: 7625883648,
                        sha256: "be3842ebaaaf8412e434ce856cb05abb0ae9033494c61bff09b289a90d7f7f8e",
                    },
                ],
            },
            Quant {
                name: "UD-IQ2_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ2_S.gguf",
                        bytes: 8422719488,
                        sha256: "f213bf4ff7dd70531cf7dea9e217baffb6b8e6a7d608bf7c175d9f155e1d000d",
                    },
                ],
            },
            Quant {
                name: "UD-Q2_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q2_K_XL.gguf",
                        bytes: 9948666784,
                        sha256: "18f1187f38e7994b05c08cb45c674b90b7f17523687c83a4614fe493f7ea739d",
                    },
                ],
            },
            Quant {
                name: "UD-IQ3_XXS",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ3_XXS.gguf",
                        bytes: 10934860704,
                        sha256: "c0b7c3038681ed2e3040456c1dd45f9858b6c2290bed172c70388a94874f3eee",
                    },
                ],
            },
            Quant {
                name: "UD-IQ3_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ3_S.gguf",
                        bytes: 12040883104,
                        sha256: "d847e2c1e4aa276e4b7b8e9ad7628050e61e165d49ab995407bc36677a6f3864",
                    },
                ],
            },
            Quant {
                name: "UD-Q3_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q3_K_XL.gguf",
                        bytes: 13146393504,
                        sha256: "7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723",
                    },
                ],
            },
            Quant {
                name: "UD-IQ4_XS",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ4_XS.gguf",
                        bytes: 14352911264,
                        sha256: "4b194b34ecec99fdfb74caef84445ccd01c987de87d96ae8ca50dc434b4b0a38",
                    },
                ],
            },
            Quant {
                name: "UD-Q4_K_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q4_K_S.gguf",
                        bytes: 15358213024,
                        sha256: "75bc9c8adba2842e72f0ab5201aaa07133c5010b566305c09187fcbdcd364017",
                    },
                ],
            },
            Quant {
                name: "Q4_0",
                files: &[
                    File {
                        path: "Qwen3.8-27B-Q4_0.gguf",
                        bytes: 16056478688,
                        sha256: "ede16c7b36e578ca87a8c70e011e4b4633a32c831c0ce76d0f474582384e671d",
                    },
                ],
            },
            Quant {
                name: "UD-Q4_K_M",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q4_K_M.gguf",
                        bytes: 16564259744,
                        sha256: "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529",
                    },
                ],
            },
            Quant {
                name: "Q4_1",
                files: &[
                    File {
                        path: "Qwen3.8-27B-Q4_1.gguf",
                        bytes: 17540705248,
                        sha256: "3e020514545c310dfc511dc8d3ddc23482b645189cb9287816d84bed6eddd4ac",
                    },
                ],
            },
            Quant {
                name: "UD-Q4_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q4_K_XL.gguf",
                        bytes: 17659407264,
                        sha256: "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211",
                    },
                ],
            },
            Quant {
                name: "UD-Q5_K_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q5_K_S.gguf",
                        bytes: 18764794784,
                        sha256: "f42f66ba89073030064027bd30fe637010b458e843d1936f89207b7e49ce80c9",
                    },
                ],
            },
            Quant {
                name: "UD-Q5_K_M",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q5_K_M.gguf",
                        bytes: 19870878624,
                        sha256: "e2771d4c10c6b77141552ea7a21631067271f17baf918f46a3cba78495f92e1e",
                    },
                ],
            },
            Quant {
                name: "UD-Q5_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q5_K_XL.gguf",
                        bytes: 20976962464,
                        sha256: "a9c4a1d9f7298dfb00c95dd83241530bc07b141ee01ec6962cd31b39d746837c",
                    },
                ],
            },
            Quant {
                name: "UD-Q6_K",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q6_K.gguf",
                        bytes: 21980441504,
                        sha256: "6cac55f876015d6d4b94b1656d23f79f424ac9b583652aedf0633dba116576a8",
                    },
                ],
            },
            Quant {
                name: "UD-Q6_K_M",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q6_K_M.gguf",
                        bytes: 23087180704,
                        sha256: "3e253088108e612dac4fe845d73945234afb4e7095638711402b8317f8f65ca7",
                    },
                ],
            },
            Quant {
                name: "UD-Q6_K_L",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q6_K_L.gguf",
                        bytes: 24181549984,
                        sha256: "2847d974be08517e53be08b1d0226970e92168b68cd31e5de0a3e13f808fba1f",
                    },
                ],
            },
            Quant {
                name: "UD-Q6_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q6_K_XL.gguf",
                        bytes: 25299061664,
                        sha256: "701d8fa9ed214ab21bfc130cd2a7df19ca89bbef7713e2dfb19f3c63696aa917",
                    },
                ],
            },
            Quant {
                name: "UD-Q8_K_L",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q8_K_L.gguf",
                        bytes: 28045695904,
                        sha256: "2a13bba36d2efa213f9275abc430c40e4d914b145bfde976f30f1bb5b7e23ac2",
                    },
                ],
            },
            Quant {
                name: "Q8_0",
                files: &[
                    File {
                        path: "Qwen3.8-27B-Q8_0.gguf",
                        bytes: 29047086048,
                        sha256: "a680f44a06920e5d689774823782006aa3acc8db95750323373b24139b67e348",
                    },
                ],
            },
            Quant {
                name: "UD-Q8_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q8_K_XL.gguf",
                        bytes: 31457991680,
                        sha256: "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
                    },
                ],
            },
            Quant {
                name: "BF16",
                files: &[
                    File {
                        path: "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
                        bytes: 49986159616,
                        sha256: "b9966e82b7a4d87028b5eae061d578ee826305ebf8baea5bfc6e09bad0ba191f",
                    },
                    File {
                        path: "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf",
                        bytes: 4671576000,
                        sha256: "92e3943c4f9bd6292a7bef82369f65fed9bfed088b9df0fb2fa2ce17c9edfa02",
                    },
                ],
            },
        ],
        mtp: Single {
            source: Source {
                repository: "unsloth/Qwen3.8-27B-GGUF",
                revision: "4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
            },
            file: File {
                path: "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
                bytes: 1369590656,
                sha256: "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e",
            },
        },
        dflash: Single {
            source: Source {
                repository: "incoai/Qwen3.8-27B-DFlash2-GGUF",
                revision: "144eb06583b4fb0b6e54bc814b16a206a240f4d2",
            },
            file: File {
                path: "Qwen3.8-27B-DFlash2-Q8_0.gguf",
                bytes: 2056414816,
                sha256: "651a1b2930c9825080480f79cf38057e681c9b175d580a357c14f67cf77ccf49",
            },
        },
        family: &[
            Norm {
                tensor: "output_norm.weight",
                sha256: "b3ba4f3231a21b1559f52115d3bffc7c28dcd03e4be22df269ef97a3f5d4bfbf",
            },
            Norm {
                tensor: "blk.0.attn_norm.weight",
                sha256: "ba6e15470f040f5b46b0533ee632b3db609cee947fe1f2b59a8b3f8d3ca9488c",
            },
            Norm {
                tensor: "blk.0.ssm_a",
                sha256: "6fa020e5e381129d391bccf078e2926e67203bd70d765ad1cb590ddad40b9c07",
            },
        ],
        shape: include_str!("../../data/qwen3.8-27b.shape"),
        types: include_str!("../../data/qwen3.8-27b.types"),
    },
    Named {
        name: "qwen3.8-flash-next",
        title: "Qwen3.8 Flash-Next",
        architecture: "qwen4exp",
        licence: Licence {
            name: "Qwen Community 1.0",
            link: "https://huggingface.co/Qwen/Qwen3.8-Flash-Next",
        },
        source: Source {
            repository: "unsloth/Qwen3.8-Flash-Next-GGUF",
            revision: "f5d175de2cf7f720d45d6064019a81fcf056e986",
        },
        quants: &[
            Quant {
                name: "UD-IQ1_S",
                files: &[
                    File {
                        path: "UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf",
                        bytes: 10946618,
                        sha256: "df6ba2c00267aa4853231fdb203ba76b67b7eadcfb372df65842760b9efa1a8d",
                    },
                    File {
                        path: "UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf",
                        bytes: 37568095648,
                        sha256: "7101e65fb6084e65c9e2c678291d8b6b62dfcce89c422958633cf5585a68cbb6",
                    },
                    File {
                        path: "UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf",
                        bytes: 28800138432,
                        sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
                    },
                ],
            },
            Quant {
                name: "UD-IQ1_M",
                files: &[
                    File {
                        path: "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf",
                        bytes: 10946618,
                        sha256: "b0d883bb9464021f31074145af74bfc2aa2d4bf0cf506f26f6f5107f4ca6ce17",
                    },
                    File {
                        path: "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00002-of-00003.gguf",
                        bytes: 39196009888,
                        sha256: "bddcd79634ccddbb2e0951345c73c6ae8bd7b12594f55a2a529474701757391e",
                    },
                    File {
                        path: "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00003-of-00003.gguf",
                        bytes: 28800138432,
                        sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
                    },
                ],
            },
            Quant {
                name: "UD-Q2_0",
                files: &[
                    File {
                        path: "UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00001-of-00003.gguf",
                        bytes: 10946618,
                        sha256: "38803c4e8d13077165aa9854502b3d4e7fef750e72a21d27a38ee42089f96ad6",
                    },
                    File {
                        path: "UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00002-of-00003.gguf",
                        bytes: 41738806688,
                        sha256: "57af20207d5f18fa72fba503806d98d65f58ba3982fe55c89c6ed6e691471acc",
                    },
                    File {
                        path: "UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00003-of-00003.gguf",
                        bytes: 28800138432,
                        sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
                    },
                ],
            },
            Quant {
                name: "UD-IQ2_XS",
                files: &[
                    File {
                        path: "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf",
                        bytes: 10946618,
                        sha256: "91e8dc8f1428ce25d48fd1f711e4bf1f42215c5bac0f32eeb5608e6ec7ae91e9",
                    },
                    File {
                        path: "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf",
                        bytes: 47021008288,
                        sha256: "11a67c82f54a9edf683d6b708062de78d803921a18a6cb2bf1dd55949b4ef9bd",
                    },
                    File {
                        path: "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf",
                        bytes: 28800138432,
                        sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
                    },
                ],
            },
            Quant {
                name: "UD-Q2_K_XL",
                files: &[
                    File {
                        path: "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "297e174dc185f2bf3ab1856461059cb8a05aa741bc27edf42461cde87e5420af",
                    },
                    File {
                        path: "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00004.gguf",
                        bytes: 49732486272,
                        sha256: "a4782511810bb61bd6b3236607a0aad05b1bfa04b90356defd202bb17e7db16d",
                    },
                    File {
                        path: "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00004.gguf",
                        bytes: 1037181344,
                        sha256: "4dffc4a1cea7ad484f2d5c711b747840e459b040b636cc8ddaa524d01e60662e",
                    },
                    File {
                        path: "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                    },
                ],
            },
            Quant {
                name: "UD-IQ3_XXS",
                files: &[
                    File {
                        path: "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "9d5644b371ffac921427c8021cc7242dab8e3ba37d7b48d1e79fe3770fbf9915",
                    },
                    File {
                        path: "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf",
                        bytes: 49946027488,
                        sha256: "aacaff3bdb9032c2c3be428167930809735f65d3cfb204eba07d85e421e7ddf4",
                    },
                    File {
                        path: "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf",
                        bytes: 4869325888,
                        sha256: "ef8f14e790ab471b363f146d5e8664eefbaf03e5776f317a1fb96a2bc7707b07",
                    },
                    File {
                        path: "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                    },
                ],
            },
            Quant {
                name: "UD-Q3_K_XL",
                files: &[
                    File {
                        path: "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "7666000ba91eb5527f8e12e0414de36766dc82a082876337f7827c2caa859143",
                    },
                    File {
                        path: "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00004.gguf",
                        bytes: 49742117248,
                        sha256: "e954cb3044ae087a003ce8cc1631c9d40fe15ae64a8befcf4aa06457848c647c",
                    },
                    File {
                        path: "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00003-of-00004.gguf",
                        bytes: 10911746208,
                        sha256: "fcce26b1e5e6e54559a7e7c2f8d6e37067ec695ff1f14bce662810bde78abe1f",
                    },
                    File {
                        path: "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                    },
                ],
            },
            Quant {
                name: "UD-IQ4_XS",
                files: &[
                    File {
                        path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "93ff23a08e5cd7501f24fa16f5b415d5807d0175e04edd3ed6a7a41b601a4eef",
                    },
                    File {
                        path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf",
                        bytes: 49604491008,
                        sha256: "13d5dc8b93d039e4cfade5a9af7037f10c97f7ec4e53f75bd2e9ae34aae54aeb",
                    },
                    File {
                        path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf",
                        bytes: 15256783680,
                        sha256: "f6b9b5934908a2043732269dd740155d0f921d0763a1dcdd3452246311651f87",
                    },
                    File {
                        path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                    },
                ],
            },
            Quant {
                name: "UD-Q4_K_XL",
                files: &[
                    File {
                        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858",
                    },
                    File {
                        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
                        bytes: 49720539552,
                        sha256: "45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4",
                    },
                    File {
                        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf",
                        bytes: 32803030176,
                        sha256: "8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82",
                    },
                    File {
                        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                    },
                ],
            },
            Quant {
                name: "UD-Q5_K_XL",
                files: &[
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00006.gguf",
                        bytes: 10946618,
                        sha256: "610922cdb1afe1094e95d7a3e86b12ee33317ebbf7320ac9344e21b6ae4bb69f",
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00002-of-00006.gguf",
                        bytes: 682434912,
                        sha256: "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e",
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00003-of-00006.gguf",
                        bytes: 54400261312,
                        sha256: "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20",
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00004-of-00006.gguf",
                        bytes: 49990245824,
                        sha256: "9ee6bbe462e6830864382d629101490625b1c95afa15492b7ad550c7bed2dd13",
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00005-of-00006.gguf",
                        bytes: 49882416192,
                        sha256: "0b2437f661f584030cb5aeb8fb1bb70f6422518a6746bfcc0304167c7b6b8beb",
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00006-of-00006.gguf",
                        bytes: 3320101792,
                        sha256: "55dd96c5ad0863b06b6393151b9ad0ac727b8d58a62e02a296ca5d5ddbfee4a3",
                    },
                ],
            },
            Quant {
                name: "UD-Q6_K_XL",
                files: &[
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00006.gguf",
                        bytes: 10946624,
                        sha256: "8bdc6bad55b6699f46f60708829932ff4018d7ac9bd309c388534fa31753bdb7",
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00002-of-00006.gguf",
                        bytes: 682434912,
                        sha256: "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e",
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00003-of-00006.gguf",
                        bytes: 54400261312,
                        sha256: "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20",
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00004-of-00006.gguf",
                        bytes: 49814108512,
                        sha256: "0ea4b599880a5a52fcd9c188ba1443f646c69c96571904ddbd6a79246a01a997",
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00005-of-00006.gguf",
                        bytes: 49419317344,
                        sha256: "9948e81ae8368144b135a7403d8c0f2cf9a6c2f9f692313865855b2832e696c9",
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00006-of-00006.gguf",
                        bytes: 14838313984,
                        sha256: "e4ae255234f42b18012f6d6eec5bf615b57479b7e0a0233c47436a321ffeec3f",
                    },
                ],
            },
            Quant {
                name: "Q8_0",
                files: &[
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf",
                        bytes: 10946624,
                        sha256: "2dabcbb53ca537a7947bc7d20414fd464eeaf4d66d43021b5b2556cc87544ad2",
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00002-of-00006.gguf",
                        bytes: 682434912,
                        sha256: "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e",
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00003-of-00006.gguf",
                        bytes: 54400261312,
                        sha256: "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20",
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00004-of-00006.gguf",
                        bytes: 49446841216,
                        sha256: "bfa634025fabbd2658bf7694bc80b90e571699c768723f844c934c7ef06c691a",
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00005-of-00006.gguf",
                        bytes: 49668930400,
                        sha256: "232a8f14cc0fa4262e7efe8593774b136fe40909e39c7a020342ddaa27259a97",
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00006-of-00006.gguf",
                        bytes: 34015618784,
                        sha256: "538a93bca918064983409a41187ad4c68640f9aced6f29564da8f551bf86d7a5",
                    },
                ],
            },
            Quant {
                name: "BF16",
                files: &[
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf",
                        bytes: 10946368,
                        sha256: "348986b2568af284eb16a0be0ccd17aa4cf0bc823de4a1c9da8e5a24365e3fd9",
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00002-of-00008.gguf",
                        bytes: 10447201664,
                        sha256: "905f21f256847501da84872c526791539a660328b85b701049d859a1c3dfa1cd",
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00003-of-00008.gguf",
                        bytes: 102400491712,
                        sha256: "fd6926a9142df95273cb92623b151f09d260f85b7c02e9469a1b610b552c6d0e",
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00004-of-00008.gguf",
                        bytes: 48394236672,
                        sha256: "e4ca944e85c400a5fecb6fd7b0ae0358b67e9bb39ded38a9a8596f8850e7e6dc",
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00005-of-00008.gguf",
                        bytes: 48367899040,
                        sha256: "c110361d1bbe8064e15c58c456cc35f0fe3d1b1329869e51b067909f83b95e6e",
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00006-of-00008.gguf",
                        bytes: 48615233984,
                        sha256: "cbce912e81f2d983e0a302ceb48554a45ecade9b083f4827d53fc8191af3aeb6",
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00007-of-00008.gguf",
                        bytes: 48367899040,
                        sha256: "23fbbbef0920c451c2fa4d9cf96d3dd167ed38c1cead608457464812d8930bc8",
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00008-of-00008.gguf",
                        bytes: 47426022016,
                        sha256: "b6e4e5c646f8f708bd471e922004aa752acbcdac1d3abb27c9d42037630916f7",
                    },
                ],
            },
        ],
        mtp: Single {
            source: Source {
                repository: "unsloth/Qwen3.8-Flash-Next-GGUF",
                revision: "f5d175de2cf7f720d45d6064019a81fcf056e986",
            },
            file: File {
                path: "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
                bytes: 2786568256,
                sha256: "5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6",
            },
        },
        dflash: Single {
            source: Source {
                repository: "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF",
                revision: "4f5a39be8f0a9e9a573ac9824251830a8f4096d9",
            },
            file: File {
                path: "Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
                bytes: 652101024,
                sha256: "541f4d6ee230747a34d4a2c6890e6e08cc8b19c461226dc1829701a544e46e8a",
            },
        },
        family: &[
            Norm {
                tensor: "output_hc_norm.weight",
                sha256: "a31d120fe2c798e3dd3172a0f215937686d01decd6bfe6173452a3d69eb082ab",
            },
            Norm {
                tensor: "blk.0.hc_attn_norm.weight",
                sha256: "a2be4ca661ebebcffddfa452dab947242d92a1f71f14a5392110be41e55398a3",
            },
            Norm {
                tensor: "blk.0.ssm_a",
                sha256: "6e38a1018f33d34678019e53974ad84738381bd8ac092f65596d4cf800ded59d",
            },
        ],
        shape: include_str!("../../data/qwen3.8-flash-next.shape"),
        types: include_str!("../../data/qwen3.8-flash-next.types"),
    },
];

#[rustfmt::skip]
pub(super) static REFERENCE: Single = Single {
    source: Source {
        repository: "unsloth/Qwen3.5-0.8B-GGUF",
        revision: "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
    },
    file: File {
        path: "Qwen3.5-0.8B-Q4_K_M.gguf",
        bytes: 532517120,
        sha256: "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
    },
};
