//! Written by tools/hub-table.py from what Hugging Face answered: do not edit. Every path, size
//! and sha256 is the API's at the revision named beside it.

use ares_core::GgmlType;

use super::{File, Licence, Named, Norm, Quant, Single, Source, Table};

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
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ1_M",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ1_M.gguf",
                        bytes: 6729166848,
                        sha256: "1b5165a7149ea51e683c8eaf23372188ad9fc9d1a795386f7a1b558acf847dc6",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ2_XXS",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ2_XXS.gguf",
                        bytes: 7206043648,
                        sha256: "f51f7340110329e897623338c9458544a88a76bfbc360808c847b8d8d0277a6c",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ2_XS",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ2_XS.gguf",
                        bytes: 7625883648,
                        sha256: "be3842ebaaaf8412e434ce856cb05abb0ae9033494c61bff09b289a90d7f7f8e",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ2_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ2_S.gguf",
                        bytes: 8422719488,
                        sha256: "f213bf4ff7dd70531cf7dea9e217baffb6b8e6a7d608bf7c175d9f155e1d000d",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q2_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q2_K_XL.gguf",
                        bytes: 9948666784,
                        sha256: "18f1187f38e7994b05c08cb45c674b90b7f17523687c83a4614fe493f7ea739d",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ3_XXS",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ3_XXS.gguf",
                        bytes: 10934860704,
                        sha256: "c0b7c3038681ed2e3040456c1dd45f9858b6c2290bed172c70388a94874f3eee",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ3_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ3_S.gguf",
                        bytes: 12040883104,
                        sha256: "d847e2c1e4aa276e4b7b8e9ad7628050e61e165d49ab995407bc36677a6f3864",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q3_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q3_K_XL.gguf",
                        bytes: 13146393504,
                        sha256: "7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ4_XS",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-IQ4_XS.gguf",
                        bytes: 14352911264,
                        sha256: "4b194b34ecec99fdfb74caef84445ccd01c987de87d96ae8ca50dc434b4b0a38",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q4_K_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q4_K_S.gguf",
                        bytes: 15358213024,
                        sha256: "75bc9c8adba2842e72f0ab5201aaa07133c5010b566305c09187fcbdcd364017",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "Q4_0",
                files: &[
                    File {
                        path: "Qwen3.8-27B-Q4_0.gguf",
                        bytes: 16056478688,
                        sha256: "ede16c7b36e578ca87a8c70e011e4b4633a32c831c0ce76d0f474582384e671d",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q4_K_M",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q4_K_M.gguf",
                        bytes: 16564259744,
                        sha256: "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "Q4_1",
                files: &[
                    File {
                        path: "Qwen3.8-27B-Q4_1.gguf",
                        bytes: 17540705248,
                        sha256: "3e020514545c310dfc511dc8d3ddc23482b645189cb9287816d84bed6eddd4ac",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q4_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q4_K_XL.gguf",
                        bytes: 17659407264,
                        sha256: "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q5_K_S",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q5_K_S.gguf",
                        bytes: 18764794784,
                        sha256: "f42f66ba89073030064027bd30fe637010b458e843d1936f89207b7e49ce80c9",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q5_K_M",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q5_K_M.gguf",
                        bytes: 19870878624,
                        sha256: "e2771d4c10c6b77141552ea7a21631067271f17baf918f46a3cba78495f92e1e",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q5_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q5_K_XL.gguf",
                        bytes: 20976962464,
                        sha256: "a9c4a1d9f7298dfb00c95dd83241530bc07b141ee01ec6962cd31b39d746837c",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q6_K",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q6_K.gguf",
                        bytes: 21980441504,
                        sha256: "6cac55f876015d6d4b94b1656d23f79f424ac9b583652aedf0633dba116576a8",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q6_K_M",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q6_K_M.gguf",
                        bytes: 23087180704,
                        sha256: "3e253088108e612dac4fe845d73945234afb4e7095638711402b8317f8f65ca7",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q6_K_L",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q6_K_L.gguf",
                        bytes: 24181549984,
                        sha256: "2847d974be08517e53be08b1d0226970e92168b68cd31e5de0a3e13f808fba1f",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q6_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q6_K_XL.gguf",
                        bytes: 25299061664,
                        sha256: "701d8fa9ed214ab21bfc130cd2a7df19ca89bbef7713e2dfb19f3c63696aa917",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q8_K_L",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q8_K_L.gguf",
                        bytes: 28045695904,
                        sha256: "2a13bba36d2efa213f9275abc430c40e4d914b145bfde976f30f1bb5b7e23ac2",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "Q8_0",
                files: &[
                    File {
                        path: "Qwen3.8-27B-Q8_0.gguf",
                        bytes: 29047086048,
                        sha256: "a680f44a06920e5d689774823782006aa3acc8db95750323373b24139b67e348",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q8_K_XL",
                files: &[
                    File {
                        path: "Qwen3.8-27B-UD-Q8_K_XL.gguf",
                        bytes: 31457991680,
                        sha256: "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "BF16",
                files: &[
                    File {
                        path: "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
                        bytes: 49986159616,
                        sha256: "b9966e82b7a4d87028b5eae061d578ee826305ebf8baea5bfc6e09bad0ba191f",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf",
                        bytes: 4671576000,
                        sha256: "92e3943c4f9bd6292a7bef82369f65fed9bfed088b9df0fb2fa2ce17c9edfa02",
                        older: &[],
                    },
                ],
                table: false,
            },
        ],
        tables: &[],
        mtp: Some(Single {
            source: Source {
                repository: "unsloth/Qwen3.8-27B-GGUF",
                revision: "4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
            },
            file: File {
                path: "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
                bytes: 1369590656,
                sha256: "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e",
                older: &[],
            },
            target_layers: &[],
        }),
        mtp_by_default: true,
        dflash: Some(Single {
            source: Source {
                repository: "incoai/Qwen3.8-27B-DFlash2-GGUF",
                revision: "144eb06583b4fb0b6e54bc814b16a206a240f4d2",
            },
            file: File {
                path: "Qwen3.8-27B-DFlash2-Q8_0.gguf",
                bytes: 2056414816,
                sha256: "651a1b2930c9825080480f79cf38057e681c9b175d580a357c14f67cf77ccf49",
                older: &[],
            },
            target_layers: &[6, 20, 34, 48, 62],
        }),
        mmproj: None,
        family: &[
            &[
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
        ],
        older_mtp: &[],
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
                        older: &[],
                    },
                    File {
                        path: "UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf",
                        bytes: 37568095648,
                        sha256: "7101e65fb6084e65c9e2c678291d8b6b62dfcce89c422958633cf5585a68cbb6",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf",
                        bytes: 28800138432,
                        sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ1_M",
                files: &[
                    File {
                        path: "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf",
                        bytes: 10946618,
                        sha256: "b0d883bb9464021f31074145af74bfc2aa2d4bf0cf506f26f6f5107f4ca6ce17",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00002-of-00003.gguf",
                        bytes: 39196009888,
                        sha256: "bddcd79634ccddbb2e0951345c73c6ae8bd7b12594f55a2a529474701757391e",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00003-of-00003.gguf",
                        bytes: 28800138432,
                        sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q2_0",
                files: &[
                    File {
                        path: "UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00001-of-00003.gguf",
                        bytes: 10946618,
                        sha256: "38803c4e8d13077165aa9854502b3d4e7fef750e72a21d27a38ee42089f96ad6",
                        older: &[],
                    },
                    File {
                        path: "UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00002-of-00003.gguf",
                        bytes: 41738806688,
                        sha256: "57af20207d5f18fa72fba503806d98d65f58ba3982fe55c89c6ed6e691471acc",
                        older: &[],
                    },
                    File {
                        path: "UD-Q2_0/Qwen3.8-Flash-Next-UD-Q2_0-00003-of-00003.gguf",
                        bytes: 28800138432,
                        sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ2_XS",
                files: &[
                    File {
                        path: "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf",
                        bytes: 10946618,
                        sha256: "91e8dc8f1428ce25d48fd1f711e4bf1f42215c5bac0f32eeb5608e6ec7ae91e9",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf",
                        bytes: 47021008288,
                        sha256: "11a67c82f54a9edf683d6b708062de78d803921a18a6cb2bf1dd55949b4ef9bd",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf",
                        bytes: 28800138432,
                        sha256: "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q2_K_XL",
                files: &[
                    File {
                        path: "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "297e174dc185f2bf3ab1856461059cb8a05aa741bc27edf42461cde87e5420af",
                        older: &[],
                    },
                    File {
                        path: "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00004.gguf",
                        bytes: 49732486272,
                        sha256: "a4782511810bb61bd6b3236607a0aad05b1bfa04b90356defd202bb17e7db16d",
                        older: &[],
                    },
                    File {
                        path: "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00004.gguf",
                        bytes: 1037181344,
                        sha256: "4dffc4a1cea7ad484f2d5c711b747840e459b040b636cc8ddaa524d01e60662e",
                        older: &[],
                    },
                    File {
                        path: "UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ3_XXS",
                files: &[
                    File {
                        path: "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "9d5644b371ffac921427c8021cc7242dab8e3ba37d7b48d1e79fe3770fbf9915",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf",
                        bytes: 49946027488,
                        sha256: "aacaff3bdb9032c2c3be428167930809735f65d3cfb204eba07d85e421e7ddf4",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf",
                        bytes: 4869325888,
                        sha256: "ef8f14e790ab471b363f146d5e8664eefbaf03e5776f317a1fb96a2bc7707b07",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q3_K_XL",
                files: &[
                    File {
                        path: "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "7666000ba91eb5527f8e12e0414de36766dc82a082876337f7827c2caa859143",
                        older: &[],
                    },
                    File {
                        path: "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00004.gguf",
                        bytes: 49742117248,
                        sha256: "e954cb3044ae087a003ce8cc1631c9d40fe15ae64a8befcf4aa06457848c647c",
                        older: &[],
                    },
                    File {
                        path: "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00003-of-00004.gguf",
                        bytes: 10911746208,
                        sha256: "fcce26b1e5e6e54559a7e7c2f8d6e37067ec695ff1f14bce662810bde78abe1f",
                        older: &[],
                    },
                    File {
                        path: "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ4_XS",
                files: &[
                    File {
                        path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "93ff23a08e5cd7501f24fa16f5b415d5807d0175e04edd3ed6a7a41b601a4eef",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf",
                        bytes: 49604491008,
                        sha256: "13d5dc8b93d039e4cfade5a9af7037f10c97f7ec4e53f75bd2e9ae34aae54aeb",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf",
                        bytes: 15256783680,
                        sha256: "f6b9b5934908a2043732269dd740155d0f921d0763a1dcdd3452246311651f87",
                        older: &[],
                    },
                    File {
                        path: "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q4_K_XL",
                files: &[
                    File {
                        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
                        bytes: 10946618,
                        sha256: "acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858",
                        older: &[],
                    },
                    File {
                        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
                        bytes: 49720539552,
                        sha256: "45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4",
                        older: &[],
                    },
                    File {
                        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf",
                        bytes: 32803030176,
                        sha256: "8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82",
                        older: &[],
                    },
                    File {
                        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
                        bytes: 28800138432,
                        sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q5_K_XL",
                files: &[
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00006.gguf",
                        bytes: 10946618,
                        sha256: "610922cdb1afe1094e95d7a3e86b12ee33317ebbf7320ac9344e21b6ae4bb69f",
                        older: &[],
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00002-of-00006.gguf",
                        bytes: 682434912,
                        sha256: "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e",
                        older: &[],
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00003-of-00006.gguf",
                        bytes: 54400261312,
                        sha256: "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20",
                        older: &[],
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00004-of-00006.gguf",
                        bytes: 49990245824,
                        sha256: "9ee6bbe462e6830864382d629101490625b1c95afa15492b7ad550c7bed2dd13",
                        older: &[],
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00005-of-00006.gguf",
                        bytes: 49882416192,
                        sha256: "0b2437f661f584030cb5aeb8fb1bb70f6422518a6746bfcc0304167c7b6b8beb",
                        older: &[],
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00006-of-00006.gguf",
                        bytes: 3320101792,
                        sha256: "55dd96c5ad0863b06b6393151b9ad0ac727b8d58a62e02a296ca5d5ddbfee4a3",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q6_K_XL",
                files: &[
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00006.gguf",
                        bytes: 10946624,
                        sha256: "8bdc6bad55b6699f46f60708829932ff4018d7ac9bd309c388534fa31753bdb7",
                        older: &[],
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00002-of-00006.gguf",
                        bytes: 682434912,
                        sha256: "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e",
                        older: &[],
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00003-of-00006.gguf",
                        bytes: 54400261312,
                        sha256: "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20",
                        older: &[],
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00004-of-00006.gguf",
                        bytes: 49814108512,
                        sha256: "0ea4b599880a5a52fcd9c188ba1443f646c69c96571904ddbd6a79246a01a997",
                        older: &[],
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00005-of-00006.gguf",
                        bytes: 49419317344,
                        sha256: "9948e81ae8368144b135a7403d8c0f2cf9a6c2f9f692313865855b2832e696c9",
                        older: &[],
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00006-of-00006.gguf",
                        bytes: 14838313984,
                        sha256: "e4ae255234f42b18012f6d6eec5bf615b57479b7e0a0233c47436a321ffeec3f",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "Q8_0",
                files: &[
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf",
                        bytes: 10946624,
                        sha256: "2dabcbb53ca537a7947bc7d20414fd464eeaf4d66d43021b5b2556cc87544ad2",
                        older: &[],
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00002-of-00006.gguf",
                        bytes: 682434912,
                        sha256: "494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e",
                        older: &[],
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00003-of-00006.gguf",
                        bytes: 54400261312,
                        sha256: "34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20",
                        older: &[],
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00004-of-00006.gguf",
                        bytes: 49446841216,
                        sha256: "bfa634025fabbd2658bf7694bc80b90e571699c768723f844c934c7ef06c691a",
                        older: &[],
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00005-of-00006.gguf",
                        bytes: 49668930400,
                        sha256: "232a8f14cc0fa4262e7efe8593774b136fe40909e39c7a020342ddaa27259a97",
                        older: &[],
                    },
                    File {
                        path: "Q8_0/Qwen3.8-Flash-Next-Q8_0-00006-of-00006.gguf",
                        bytes: 34015618784,
                        sha256: "538a93bca918064983409a41187ad4c68640f9aced6f29564da8f551bf86d7a5",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "BF16",
                files: &[
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf",
                        bytes: 10946368,
                        sha256: "348986b2568af284eb16a0be0ccd17aa4cf0bc823de4a1c9da8e5a24365e3fd9",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00002-of-00008.gguf",
                        bytes: 10447201664,
                        sha256: "905f21f256847501da84872c526791539a660328b85b701049d859a1c3dfa1cd",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00003-of-00008.gguf",
                        bytes: 102400491712,
                        sha256: "fd6926a9142df95273cb92623b151f09d260f85b7c02e9469a1b610b552c6d0e",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00004-of-00008.gguf",
                        bytes: 48394236672,
                        sha256: "e4ca944e85c400a5fecb6fd7b0ae0358b67e9bb39ded38a9a8596f8850e7e6dc",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00005-of-00008.gguf",
                        bytes: 48367899040,
                        sha256: "c110361d1bbe8064e15c58c456cc35f0fe3d1b1329869e51b067909f83b95e6e",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00006-of-00008.gguf",
                        bytes: 48615233984,
                        sha256: "cbce912e81f2d983e0a302ceb48554a45ecade9b083f4827d53fc8191af3aeb6",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00007-of-00008.gguf",
                        bytes: 48367899040,
                        sha256: "23fbbbef0920c451c2fa4d9cf96d3dd167ed38c1cead608457464812d8930bc8",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen3.8-Flash-Next-BF16-00008-of-00008.gguf",
                        bytes: 47426022016,
                        sha256: "b6e4e5c646f8f708bd471e922004aa752acbcdac1d3abb27c9d42037630916f7",
                        older: &[],
                    },
                ],
                table: false,
            },
        ],
        tables: &[],
        mtp: Some(Single {
            source: Source {
                repository: "unsloth/Qwen3.8-Flash-Next-GGUF",
                revision: "f5d175de2cf7f720d45d6064019a81fcf056e986",
            },
            file: File {
                path: "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
                bytes: 2786568256,
                sha256: "5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6",
                older: &[],
            },
            target_layers: &[],
        }),
        mtp_by_default: true,
        dflash: Some(Single {
            source: Source {
                repository: "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF",
                revision: "4f5a39be8f0a9e9a573ac9824251830a8f4096d9",
            },
            file: File {
                path: "Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
                bytes: 652101024,
                sha256: "541f4d6ee230747a34d4a2c6890e6e08cc8b19c461226dc1829701a544e46e8a",
                older: &[],
            },
            target_layers: &[6, 16, 26, 36, 46],
        }),
        mmproj: None,
        family: &[
            &[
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
        ],
        older_mtp: &[],
        shape: include_str!("../../data/qwen3.8-flash-next.shape"),
        types: include_str!("../../data/qwen3.8-flash-next.types"),
    },
    Named {
        name: "qwen4-35b-a3b",
        title: "Qwen4 35B-A3B",
        architecture: "qwen4exp",
        licence: Licence {
            name: "Apache-2.0",
            link: "https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE",
        },
        source: Source {
            repository: "unsloth/Qwen4-35B-A3B-GGUF",
            revision: "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
        },
        quants: &[
            Quant {
                name: "UD-IQ1_S",
                files: &[
                    File {
                        path: "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                        bytes: 9752076384,
                        sha256: "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee",
                        older: &[
                            "83f6df72874c45d9340bb44a4de493a20484422035cb1c9b25cbf36d807a9a96",
                        ],
                    },
                    File {
                        path: "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ1_M",
                files: &[
                    File {
                        path: "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf",
                        bytes: 10825818208,
                        sha256: "0853d8fb30bf39283ae641ace1a882db3525618c7a3e08c0dd56c9d4655810fe",
                        older: &[
                            "0e9808d380980e82a8bee74e3c5df7d009b0c2534d9649f277a6cb22d1e3a7bf",
                        ],
                    },
                    File {
                        path: "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ2_XXS",
                files: &[
                    File {
                        path: "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                        bytes: 11876524128,
                        sha256: "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b",
                        older: &[
                            "514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295",
                        ],
                    },
                    File {
                        path: "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ2_XS",
                files: &[
                    File {
                        path: "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
                        bytes: 12954108000,
                        sha256: "790e2aa968be66f52fd0a0c0d34d41f7f4c1695e63bdb6e72212027076a2b155",
                        older: &[
                            "cce1a248ac223b741c02c8acb73d50686ce45b9fd2f6ee803a97900217272569",
                        ],
                    },
                    File {
                        path: "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ2_S",
                files: &[
                    File {
                        path: "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
                        bytes: 14020075616,
                        sha256: "b3564a9210e118b22a3062d741ab28a8e1038f6a94ae9b8e0ae3217cb368f8c4",
                        older: &[
                            "532ceb5d5b32f90d3a75abc52d574440c1eef7bc4b8c32449e26bd33865157fc",
                        ],
                    },
                    File {
                        path: "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ2_M",
                files: &[
                    File {
                        path: "UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
                        bytes: 15092736096,
                        sha256: "8d1e8959bfc6d8311ddb67caf71b3334fccff0d74550abccf89b92babd1327cd",
                        older: &[
                            "01099c649b59bf60a5560403b198c0b95267fa631393d108e8ad2580b130be38",
                        ],
                    },
                    File {
                        path: "UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q2_K_XL",
                files: &[
                    File {
                        path: "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
                        bytes: 16161538144,
                        sha256: "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406",
                        older: &[
                            "3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a",
                        ],
                    },
                    File {
                        path: "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ3_XXS",
                files: &[
                    File {
                        path: "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
                        bytes: 17214963808,
                        sha256: "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30",
                        older: &[
                            "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb",
                        ],
                    },
                    File {
                        path: "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ3_S",
                files: &[
                    File {
                        path: "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
                        bytes: 18288935008,
                        sha256: "f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b",
                        older: &[
                            "63ad2e3c3a7c34cc35d68f94e57a9de3b809831f869510fc2a31663874f21f74",
                        ],
                    },
                    File {
                        path: "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q3_K_XL",
                files: &[
                    File {
                        path: "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                        bytes: 19360743520,
                        sha256: "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810",
                        older: &[
                            "3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967",
                        ],
                    },
                    File {
                        path: "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ4_XS",
                files: &[
                    File {
                        path: "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                        bytes: 20516282464,
                        sha256: "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
                        older: &[
                            "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",
                        ],
                    },
                    File {
                        path: "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-IQ4_NL",
                files: &[
                    File {
                        path: "UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
                        bytes: 21581766752,
                        sha256: "4bf992f33edca0846495fd2ca4cf2ebd1bebca039447bebeb0d990d816b6d119",
                        older: &[
                            "0a424f33976fab7bd827b2234482eb53e1b330bda3fc8a9c2d0fdb0c8c67c71b",
                        ],
                    },
                    File {
                        path: "UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q4_K_S",
                files: &[
                    File {
                        path: "UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
                        bytes: 22655508576,
                        sha256: "abc32169ddeeec56f2a246a9372d2456ffe03073b5ef0fd901a9f38fe77f3080",
                        older: &[
                            "2c7ff82385a3c49321cc38c45f9f69b637d896237ee9d8111c3dbe7b6c5e79df",
                        ],
                    },
                    File {
                        path: "UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q4_K_M",
                files: &[
                    File {
                        path: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                        bytes: 23664328800,
                        sha256: "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
                        older: &[
                            "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76",
                        ],
                    },
                    File {
                        path: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q4_K_XL",
                files: &[
                    File {
                        path: "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                        bytes: 24719106144,
                        sha256: "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
                        older: &[
                            "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",
                        ],
                    },
                    File {
                        path: "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                        bytes: 11520258240,
                        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q5_K_S",
                files: &[
                    File {
                        path: "UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf",
                        bytes: 25898205792,
                        sha256: "e65c5fe755ffb60147fd533a185d310a0a25d09237537dd8081a0d8595401f46",
                        older: &[
                            "391a4f7bd7ed026dd346092b8f7270d653ac6356c347c3179540bc75be68288f",
                        ],
                    },
                    File {
                        path: "UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00002-of-00002.gguf",
                        bytes: 15360344256,
                        sha256: "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q5_K_M",
                files: &[
                    File {
                        path: "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
                        bytes: 27017822816,
                        sha256: "c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d",
                        older: &[
                            "413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e",
                        ],
                    },
                    File {
                        path: "UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf",
                        bytes: 15360344256,
                        sha256: "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q5_K_XL",
                files: &[
                    File {
                        path: "UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf",
                        bytes: 27838636640,
                        sha256: "22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3",
                        older: &[
                            "763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a",
                        ],
                    },
                    File {
                        path: "UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf",
                        bytes: 15360344256,
                        sha256: "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q6_K",
                files: &[
                    File {
                        path: "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
                        bytes: 29186981984,
                        sha256: "7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a",
                        older: &[
                            "51a62faf719e54096d462a20aa7cb8061213bc5a875c6ba59697461ad3cf52f4",
                        ],
                    },
                    File {
                        path: "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf",
                        bytes: 21760487616,
                        sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q6_K_XL",
                files: &[
                    File {
                        path: "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
                        bytes: 30450999392,
                        sha256: "106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33",
                        older: &[
                            "078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d",
                        ],
                    },
                    File {
                        path: "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
                        bytes: 21760487616,
                        sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "Q8_0",
                files: &[
                    File {
                        path: "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
                        bytes: 38232743776,
                        sha256: "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04",
                        older: &[
                            "f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8",
                        ],
                    },
                    File {
                        path: "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
                        bytes: 21760487616,
                        sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "UD-Q8_K_XL",
                files: &[
                    File {
                        path: "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
                        bytes: 40530169952,
                        sha256: "30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8",
                        older: &[
                            "fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7",
                        ],
                    },
                    File {
                        path: "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
                        bytes: 21760487616,
                        sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                        older: &[],
                    },
                ],
                table: true,
            },
            Quant {
                name: "BF16",
                files: &[
                    File {
                        path: "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
                        bytes: 36113704416,
                        sha256: "395c2816afa6350a6ad980d892c562912962d59c3057bde68c186536ead23bf1",
                        older: &[],
                    },
                    File {
                        path: "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
                        bytes: 35736365888,
                        sha256: "abb6e4ca93dbed61788cddb2d27e2c9d1f8b75997a86637c54a234b05d79bbb4",
                        older: &[
                            "9a246475f213489e57de82cea4838838f71d82c18dd084ac237107172d21d61f",
                        ],
                    },
                    File {
                        path: "BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
                        bytes: 40960917696,
                        sha256: "44bd68cdb9d018921156a0f8616163ca89876c37f61152f8ecb88f6496d11dc9",
                        older: &[],
                    },
                ],
                table: true,
            },
        ],
        tables: &[
            Table {
                ty: GgmlType::BF16,
                file: File {
                    path: "engram/Qwen4-35B-A3B-engram-BF16.gguf_file",
                    bytes: 40960917696,
                    sha256: "a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f",
                    older: &[],
                },
            },
            Table {
                ty: GgmlType::Q8_0,
                file: File {
                    path: "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
                    bytes: 21760487616,
                    sha256: "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec",
                    older: &[],
                },
            },
            Table {
                ty: GgmlType::Q5_1,
                file: File {
                    path: "engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file",
                    bytes: 15360344256,
                    sha256: "00cb6246372f4365b26eeda2fbda9c73f3a4292477e856be90e61aaf5759d0ae",
                    older: &[],
                },
            },
            Table {
                ty: GgmlType::IQ4_NL,
                file: File {
                    path: "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
                    bytes: 11520258240,
                    sha256: "da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b",
                    older: &[],
                },
            },
        ],
        mtp: Some(Single {
            source: Source {
                repository: "unsloth/Qwen4-35B-A3B-GGUF",
                revision: "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
            },
            file: File {
                path: "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
                bytes: 2006805984,
                sha256: "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6",
                older: &[],
            },
            target_layers: &[],
        }),
        mtp_by_default: true,
        dflash: None,
        mmproj: None,
        family: &[
            &[
                Norm {
                    tensor: "output_hc_norm.weight",
                    sha256: "0837e40f4625793182f4dd91c55d75322de6ff52c52a0691119c5042926f4c34",
                },
                Norm {
                    tensor: "blk.0.hc_attn_norm.weight",
                    sha256: "5df3323c8a2492249037aa2a40b8615b8241b3c78a0d5840e454fe7b0898b1c9",
                },
                Norm {
                    tensor: "blk.0.ssm_a",
                    sha256: "094579a070c826b86620235aa13fc130515ba693d2bbe5ab6e191947f2e25457",
                },
            ],
        ],
        older_mtp: &[
            Norm {
                tensor: "blk.40.nextn.enorm.weight",
                sha256: "20a4b76667e3abac34f974d4411b0fc0e7d6445a00e6c79c1f764e55b9071066",
            },
        ],
        shape: include_str!("../../data/qwen4-35b-a3b.shape"),
        types: include_str!("../../data/qwen4-35b-a3b.types"),
    },
    Named {
        name: "muse-glimmer",
        title: "Muse Glimmer 1.5 30B",
        architecture: "muse-glimmer",
        licence: Licence {
            name: "Apache-2.0",
            link: "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE",
        },
        source: Source {
            repository: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
            revision: "1491ead86f7115fd71108463163dbe4382e749d1",
        },
        quants: &[
            Quant {
                name: "UD-IQ2_XXS",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
                        bytes: 10740580128,
                        sha256: "e47bd96abd79f277b86a73869b8cdcd29236b8a3a292940aff608cf5ea921339",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ2_XS",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf",
                        bytes: 11508309792,
                        sha256: "156983ef904295d7f4d729ea319eb59c305b182d9c58dd7659a256675c2b8909",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ2_M",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf",
                        bytes: 12251578656,
                        sha256: "83973dd66f8775abfddc37c5cf19c84be5e5834fd07ae50c1cfbe0dcfacd5043",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q2_K_XL",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf",
                        bytes: 12439331104,
                        sha256: "757a054e63a25605232c29a333909737d67536b99e1ba04416fdcd706ce95b26",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ3_XXS",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf",
                        bytes: 13124419872,
                        sha256: "918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ3_M",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf",
                        bytes: 13354025248,
                        sha256: "35f3b01dde6e168d973ce8af4b6a7495acd92c4d05eb116af53f991168e71595",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q3_K_XL",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf",
                        bytes: 14115152160,
                        sha256: "8a52c27e22b8b87391d601a379ba122d27dc7e23b97ac7a477e85ea34cf8e5e0",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ4_XS",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf",
                        bytes: 15678766368,
                        sha256: "99ffe674d68fe1fa100f27b635cf7f75387f08a1660accad96a27609b89f412b",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q4_K_XL",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
                        bytes: 15686273120,
                        sha256: "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "NVFP4",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-NVFP4.gguf",
                        bytes: 16358746144,
                        sha256: "5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q5_K_M",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf",
                        bytes: 19194299168,
                        sha256: "522167651d54599f1531eff28071d08617be6128256eb2079afae07f0662f349",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q5_K_L",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-Q5_K_L.gguf",
                        bytes: 19768552224,
                        sha256: "4f458a45a6bf5e9d58652ec482935ea43933432d017cec881510059433507ca4",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q5_K_XL",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf",
                        bytes: 21777060128,
                        sha256: "875403b2b9fa8764ad62953b323f196814361ef3067f50e645f329f31869cb54",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q6_K_XL",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf",
                        bytes: 26245435936,
                        sha256: "0ebdc4f468f57a18a26afb9bb1d62cef9afb8d98d88c2dc669a6632412606bfc",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "Q8_0",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-Q8_0.gguf",
                        bytes: 29612982336,
                        sha256: "3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "BF16",
                files: &[
                    File {
                        path: "Muse-Glimmer-1.5-30B-BF16.gguf",
                        bytes: 55725521120,
                        sha256: "f370c4c7b51cf69b9e53070555a724067efb1e11ac64b324cc17e802dd953e87",
                        older: &[],
                    },
                ],
                table: false,
            },
        ],
        tables: &[],
        mtp: None,
        mtp_by_default: false,
        dflash: Some(Single {
            source: Source {
                repository: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
                revision: "1491ead86f7115fd71108463163dbe4382e749d1",
            },
            file: File {
                path: "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
                bytes: 1883987232,
                sha256: "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9",
                older: &[],
            },
            target_layers: &[2, 14, 26, 38, 50],
        }),
        mmproj: None,
        family: &[
            &[
                Norm {
                    tensor: "output_norm.weight",
                    sha256: "ac1de3268769f0c03eab08773aa1b9f35b01eaec426d5787ebae65c6d377e407",
                },
                Norm {
                    tensor: "blk.0.attn_norm.weight",
                    sha256: "92a0e221727d81cabe26f1267bf5ef24a244247248cee9c4c13d85d95de01b5a",
                },
                Norm {
                    tensor: "blk.0.ffn_norm.weight",
                    sha256: "d540aa48b072aea9cf2ad70422be5de4a968c5bec7439c6e0c935c346cca70a0",
                },
            ],
            &[
                Norm {
                    tensor: "output_norm.weight",
                    sha256: "9e8f656de07d5629bbc7ec4f19ee7f8910af79c5d4903ad6b68f655aecbcda98",
                },
                Norm {
                    tensor: "blk.0.attn_norm.weight",
                    sha256: "020cb7e74aa409794e380f061410234a39fe2ec5a680535b1505e88c1f819f41",
                },
                Norm {
                    tensor: "blk.0.ffn_norm.weight",
                    sha256: "39680a7e7bc9efcd5c97a8a03acac38ab4a49bddd416984cde768cb3863b98c3",
                },
            ],
            &[
                Norm {
                    tensor: "output_norm.weight",
                    sha256: "a8d731b2b6ef07c6ae3a57ba6404326f9837159ef90b714ccf9eaa9990e87dba",
                },
                Norm {
                    tensor: "blk.0.attn_norm.weight",
                    sha256: "d9088035eaf76ef5ca341fca13eac7b2045a2cdfe2c1c5e976409fb4c72a3459",
                },
                Norm {
                    tensor: "blk.0.ffn_norm.weight",
                    sha256: "5ade2a412182275417ea67345921bd52f28b69d1c0f52da67f89ea35187c7f01",
                },
            ],
        ],
        older_mtp: &[],
        shape: include_str!("../../data/muse-glimmer.shape"),
        types: include_str!("../../data/muse-glimmer.types"),
    },
    Named {
        name: "mistral-5-nano",
        title: "Mistral 5 Nano",
        architecture: "nemochonk",
        licence: Licence {
            name: "Mistral 5 Ecosystem Open-Weight License",
            link: "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md",
        },
        source: Source {
            repository: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
            revision: "230bd63684ec5070de38c6feecec8ce2767de429",
        },
        quants: &[
            Quant {
                name: "UD-IQ2_XXS",
                files: &[
                    File {
                        path: "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
                        bytes: 26760020512,
                        sha256: "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q2_K_XL",
                files: &[
                    File {
                        path: "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf",
                        bytes: 38325811744,
                        sha256: "fd09188dc98e3e33729367362be9d7287440c0c5a727de7b8f621d54efbad329",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-IQ3_XXS",
                files: &[
                    File {
                        path: "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf",
                        bytes: 41400149536,
                        sha256: "188ff74867fc4e4658269c961164232537bb8a7bc1666b6d91a780c1a5861e29",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q3_K_XL",
                files: &[
                    File {
                        path: "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
                        bytes: 49906151968,
                        sha256: "47fc2bff47fa9bfa7298aac15229bb436e843fd4d1340b29928a1d7f48687821",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q4_K_XL",
                files: &[
                    File {
                        path: "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
                        bytes: 49524185280,
                        sha256: "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d",
                        older: &[],
                    },
                    File {
                        path: "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf",
                        bytes: 3858659584,
                        sha256: "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4",
                        older: &[],
                    },
                ],
                table: false,
            },
            Quant {
                name: "UD-Q8_K_XL",
                files: &[
                    File {
                        path: "UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf",
                        bytes: 49963182176,
                        sha256: "6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392",
                        older: &[],
                    },
                    File {
                        path: "UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf",
                        bytes: 8061577568,
                        sha256: "9186494fce5b6b12c1dd8a3dfc8ce05d28cc10bd8b6d5e82c95be21d1b286c26",
                        older: &[],
                    },
                ],
                table: false,
            },
        ],
        tables: &[],
        mtp: Some(Single {
            source: Source {
                repository: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                revision: "230bd63684ec5070de38c6feecec8ce2767de429",
            },
            file: File {
                path: "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
                bytes: 3530492736,
                sha256: "634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce",
                older: &[],
            },
            target_layers: &[],
        }),
        mtp_by_default: true,
        dflash: None,
        mmproj: Some(Single {
            source: Source {
                repository: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                revision: "230bd63684ec5070de38c6feecec8ce2767de429",
            },
            file: File {
                path: "mmproj-BF16.gguf",
                bytes: 3375479264,
                sha256: "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b",
                older: &[],
            },
            target_layers: &[],
        }),
        family: &[
            &[
                Norm {
                    tensor: "output_norm.weight",
                    sha256: "d91a7d0232a7346d18e05150b1ec08afbb6876fcd671467f0a4eb62cbc729752",
                },
                Norm {
                    tensor: "blk.0.attn_norm.weight",
                    sha256: "8f0827bc35340cdb17a479f7afe39f56285eeab8b68b80fd5e3d17c6e97682fa",
                },
                Norm {
                    tensor: "blk.0.ssm_a.weight",
                    sha256: "23f564c0c0579f722616923b759510f335a950cfe4108e08424f93050c342ce0",
                },
            ],
        ],
        older_mtp: &[],
        shape: include_str!("../../data/mistral-5-nano.shape"),
        types: include_str!("../../data/mistral-5-nano.types"),
    },
];
