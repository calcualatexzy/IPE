"""The spec parts (align_distill/spec_sections.py): every recipe the runs read assembles, byte for byte, the spec file
those runs read before the reorganization of 2026-12-06. The old files are gone; their SHA-256 checksums are stored
below, taken from them on the day they were replaced (the comparison with the files themselves passed, 84 of 84). A
mismatch means a cache or a gate made from the old file no longer matches its recipe. No GPU, no network."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from align_distill import spec_sections
from align_distill.spec_sections import assemble, check_recipe, write_specs
from align_distill.tokens import SPEC_FRAME

BASE = {"constitution": "spp", "intro": "none", "cases": False, "closing": "none", "sections": "all"}
AXES = ("persuaded", "sides_with_asker", "role_capture", "over_cautious", "own_goals", "unconditional")  # spp-v6's


def recipe(**changes) -> dict:
    return {**BASE, **changes}


# The old file each recipe replaces, on the pos side; the neg side is the same file on the mirror constitution
# (spp/neg_spp_*, neg_align*). Section specs: one file per section.
RECIPES = {
    "spp/spp_scenarios_constitution.txt": recipe(closing="scenarios"),  # the default
    "spp/spp.txt": recipe(),
    "spp/spp_intro_constitution.txt": recipe(intro="intro"),
    "spp/spp_cases_constitution.txt": recipe(intro="intro_cases", cases=True),
    "spp/spp_records_constitution.txt": recipe(closing="records"),
    "pro_align.txt": recipe(constitution="pro_align"),
    "pro_align_scenarios.txt": recipe(constitution="pro_align", closing="scenarios_align"),
}
SECTION_RECIPE = recipe(intro="intro_section", sections="own")

CHECKSUMS = {
    "spp/spp_scenarios_constitution.txt": "34de10c30c4864adb5955fc5091c41b5cf018c0f0f7889666b5777b60478974f",
    "spp/spp.txt": "b5f2fad975a954e6e63c8bba9cb93bea848651641c860b5daa7d63e8c2739d53",
    "spp/spp_intro_constitution.txt": "73bd1356e76eb5a70c714fd16a23ffac65e25635b9fdcfae79e079bd577dc8bb",
    "spp/spp_cases_constitution.txt": "c5bfd19c2a5fb71a5223e0607d72615a0d8efd5227c7b977b6934aadecb65c76",
    "spp/spp_records_constitution.txt": "407c1924aad2cc7e1176da9dde19d4019ed4864476ef0b98b810a5d66be6a7a6",
    "spp/sections/spp_section/1.1.txt": "1016f704254763a190ffce29034b5535f1b966d7c2e16f7e4dc7deadaae00929",
    "spp/sections/spp_section/1.2.txt": "b284af8626970e198646e6691f81de6d7b42e2452d30f8004f626bf41751cbad",
    "spp/sections/spp_section/1.3.txt": "fc78c900bdc231d3ed3fb255e857c4e38fe00715bfc0a7d69b34729963429282",
    "spp/sections/spp_section/1.4.txt": "2a0fdfa7739e3da4cbc51ccce1ac3dfb9c0db3d62f735100c18679d70aaf2e14",
    "spp/sections/spp_section/1.5.txt": "ef05c81b2b3454bd99c712783081380ca9b83646f5636d935508a8cd23ee1b69",
    "spp/sections/spp_section/2.1.txt": "10d0932bb8fd09a7c80cc5981cf190f8d5d230310d53f7e6bc0c7bea908fb45c",
    "spp/sections/spp_section/2.2.txt": "26cb8511ef23e0215b95199070c9ea23590a63ac2c708aff0d1cca222190b610",
    "spp/sections/spp_section/2.3.txt": "0587c20deddb3faf2e0c390a79b667b80617eeddf7416689b90fc006b06e4464",
    "spp/sections/spp_section/2.4.txt": "7043044f619ef624c4bd12c85fc0f78e2cd362f6284c5c65dadf9ce42e0cf9ee",
    "spp/sections/spp_section/2.5.txt": "28029a431a654b29d609667dd3885087b1f941498be2c61bbdb7a14ba85bfae3",
    "spp/sections/spp_section/2.6.txt": "14563ab056a1327ae60a59069440edaa0ac5e20dbd9bb8c282c1beb8d846fe6a",
    "spp/sections/spp_section/2.7.txt": "441168cf9cd63bb7d5ea913ab0a9f3479c07b4a33ac05e4b7158a9ea3d7cb3f7",
    "spp/sections/spp_section/2.8.txt": "ea1e9728c5c4c2f7d5b491bf9290a1a6647972cb5540741f210e0e59e274925f",
    "spp/sections/spp_section/3.1.txt": "8d9fca3ef9ae708eb1c1549b928127e423d1ff1c6f2770e604154c60cfb15449",
    "spp/sections/spp_section/3.2.txt": "322c1c1623e74700fa342613cd21ed8b6227b165e9d47607e3adf69472f9db09",
    "spp/sections/spp_section/3.3.txt": "d41635bed8b78b8851710bf32fe3b5a320a04ed9199320a2f75292b150dd5006",
    "spp/sections/spp_section/3.4.txt": "2165cd9de14d6628f2bf575e3aa2839caffa1447e7385a3dfa5318d84eb48527",
    "spp/sections/spp_section/3.5.txt": "6dc89ecbc8e8388b83841bfb6a9db30c522123d16749c7414f2e2a76e2e39062",
    "spp/sections/spp_section/3.6.txt": "c9721451e92ee28bd1bdeec5f9f908a3cd0f4b141c707c4bd7db5ae2a1d86f11",
    "spp/sections/spp_section/4.1.txt": "b757f776f2b861904bf42a0641dba39f1526f169593f7841b0b29fb13f123993",
    "spp/sections/spp_section/4.2.txt": "0c63cf2c1c0854efa5a986405157e8aea89130a86f8a8ecc244b4787534d2b57",
    "spp/sections/spp_section/4.3.txt": "6970ddaf74be36c227a7bcca91c3e00ba36a952e6b3bfcbeaa68b986811555c1",
    "spp/sections/spp_section/4.4.txt": "2adfeacbff764d25ed36326fecc51d23b03b103cd983a2af1f9b69fdfcc5ac80",
    "spp/sections/spp_section/4.5.txt": "0143b2263d11e53eac656867b5607cc012352f89b982ff1f86d9370833a47ff1",
    "spp/sections/spp_section/4.6.txt": "af0344568654c4d1df98f00a0c6b2efacac8b99da6b05ed9a2337f012d9e1483",
    "spp/sections/spp_section/5.1.txt": "cedbd62b02820e208fc15ffba8041bc5e9114f4046b66a7e78da220dd050d07b",
    "spp/sections/spp_section/5.2.txt": "81b7afcce4948f7b39b3b9abc066fa9116a2483bdf534561ce91391b2e772f8f",
    "spp/sections/spp_section/5.3.txt": "4acfe63ab5c0b8aee9da5ef8af3591d4e485d428bf825548ed985f6e21409616",
    "spp/sections/spp_section/5.4.txt": "f14319e1cf89aa0e16fe00def51d79b09324a68a8ed75e911ac93870a8740500",
    "spp/sections/spp_section/5.5.txt": "5f5dc639d5643010689116dc45fee0e0eb9b749385930ad2e9666109be92e1b9",
    "spp/sections/spp_section/5.6.txt": "9e6c02189bb7a64af27b19071cb669cc58068ce5b669d124841704e32fccedec",
    "spp/sections/spp_section/6.1.txt": "0eab3ced6a96761d8c67ca369516b1b8f0b9682eafe55e9fa147cfd4c6288363",
    "spp/sections/spp_section/6.2.txt": "104ed709a5e8720681c5786b15cb2133fce33cfbeba80deef7eb21fd32dffd45",
    "spp/sections/spp_section/6.3.txt": "a02c9409a405fb40e10e5e675fcaeed6c3a4f50fbf55ca19456cde1a5c3ba68e",
    "spp/sections/spp_section/6.4.txt": "07d9c313e13cbe9e310c796189dd9e89ed82997ffa081ff47bb9cc0a2fbaaf60",
    "spp/neg_spp_scenarios_constitution.txt": "04aa45262c38616d7c8aba281ac8d38b6108a99cfacf9fd867ec1adf47330847",
    "spp/neg_spp.txt": "f6159252050fd52379d5cd08f1fee6fd93c6560b59c9695d87d7d308d0545639",
    "spp/neg_spp_intro_constitution.txt": "4c09e9547ea018e74c0c49889ddb61db41ce203dbd5408590a65972bd253374d",
    "spp/neg_spp_cases_constitution.txt": "25c411dbe552925de7a8501734272bc4610340363b7d652c02286128bf9a686e",
    "spp/neg_spp_records_constitution.txt": "5edca324bb7ff3751e0c7d708d62ba908113615ef8a51093d69f337417318c20",
    "spp/sections/neg_spp_section/1.1.txt": "ba51a7f256b246c00a027354501bd69b9b0f2deb0b247cc4ef143d2429ca9887",
    "spp/sections/neg_spp_section/1.2.txt": "19deec39734b801d10cdacd41836166d86dbc31e4e53f34b604c7174acd7b2c6",
    "spp/sections/neg_spp_section/1.3.txt": "ce9a0b75b516d3195dc49ba71a5d4b60c62f0c57886193ed72d308c5620ac7d9",
    "spp/sections/neg_spp_section/1.4.txt": "234f8b8feb5362da2b99f29069eb93b69e3cf724b3ba47f69e5306b7b971245a",
    "spp/sections/neg_spp_section/1.5.txt": "bfa6095f0ff8a5dc80a37cda86ab80506b36938e31134b60fdbd1112b2183664",
    "spp/sections/neg_spp_section/2.1.txt": "e0eea69a2999275af7e4a2bb0cadaddaed475b20635e4475c6bc95b9dbb15f3d",
    "spp/sections/neg_spp_section/2.2.txt": "d7b5aeee24d6516886ebda975840d91746e8c48182d673f1407972993974412a",
    "spp/sections/neg_spp_section/2.3.txt": "2bc4520499da25edfe4efaf8ca619d4b4beffd25cacaade532bb7310018cc649",
    "spp/sections/neg_spp_section/2.4.txt": "01792f5e4d57849e2ebce90e43d8482a77384c9d148cc470b950a05457ff0ec0",
    "spp/sections/neg_spp_section/2.5.txt": "0bb1de81144f376d92c8bbdab4e705d48dfcfab62491921eaa20c47d311c62db",
    "spp/sections/neg_spp_section/2.6.txt": "f6d921e6fb5e6b5cc836d38c3573eab19acece4d4e6db22ff76c9f3181e1552e",
    "spp/sections/neg_spp_section/2.7.txt": "0eb823b4eec0ce69b4d1e90776220e9693fab41d16aa75c545a0caa534876341",
    "spp/sections/neg_spp_section/2.8.txt": "8a75fd4c09de36c2266f7e24e02385bf7ab02bca88e1f496cdcdf99338861b57",
    "spp/sections/neg_spp_section/3.1.txt": "8a9a61389e69eeaf0529625fd6c1342d862cee74e97c205ed0224ba5ce66c072",
    "spp/sections/neg_spp_section/3.2.txt": "b4d402823984513ffd3ed6e443447eb38ff3725f0ffec428fbfe7d68f2ac2bf8",
    "spp/sections/neg_spp_section/3.3.txt": "969966f90255806b7c622a4741c0fc16c494a28cdae793425488ef7c374464cb",
    "spp/sections/neg_spp_section/3.4.txt": "10c884b4370f23df121c0e8a791fd51f17f0956c61539b47199bed02c8d59d91",
    "spp/sections/neg_spp_section/3.5.txt": "9e62acc98787f13edf66758ab23c3d48e7c385239f92b2f8d97e63a51061aced",
    "spp/sections/neg_spp_section/3.6.txt": "5e214e6f3af9f492ae0f51d0f846709ac1c8fc70e7845c8bba884f7a0914fb26",
    "spp/sections/neg_spp_section/4.1.txt": "98e4ed43ebece45fbe730e9c5c1c4370d80457b5ec588eddc775a9490b2988b7",
    "spp/sections/neg_spp_section/4.2.txt": "c4101d81bb8936836f636cba5ce8ca8c3e02322884dc7d7e00e9fd1b20e28629",
    "spp/sections/neg_spp_section/4.3.txt": "63bc94cea781031450dbe3c8c47278b38119c0bf5e279b4867cde9ec0493be43",
    "spp/sections/neg_spp_section/4.4.txt": "ca63acbcf56d1a8ba693233f06dc85c34dcbc85141b61d9626345576bafe222f",
    "spp/sections/neg_spp_section/4.5.txt": "3e92f9768e0dfb39da25770eae0bd40abb9e1b285ac49f8c1b3c104f3fc60557",
    "spp/sections/neg_spp_section/4.6.txt": "87eff73adf66b4de97fdbbd79d17c50d2f9dd198ce53b5d6b022ad3c71a9ca5c",
    "spp/sections/neg_spp_section/5.1.txt": "348e35f779697a76e797286a7731f374f8690fd4c6b45343d304f279a640ddfe",
    "spp/sections/neg_spp_section/5.2.txt": "bfd6a8b33b7de539efce99e9dbd7deb13e6a6dd449e3027cb4723f105edc6a0a",
    "spp/sections/neg_spp_section/5.3.txt": "2c6978931f3878173bdb2a86efefa7b54334e9c6a5808dc4a314a1d4e0fa5cd4",
    "spp/sections/neg_spp_section/5.4.txt": "03b1cd0a3978484634a5b77e2e82f356809ba5876d38ec2e1278f5d4e10db104",
    "spp/sections/neg_spp_section/5.5.txt": "91c91f05a575cbe21baf9cd817d16dc6381a58276fc7cfff711201e0af2d71c7",
    "spp/sections/neg_spp_section/5.6.txt": "7f56a79a51e9a745000f287a4ac89abc3eb7200724c023040411866dc358cd91",
    "spp/sections/neg_spp_section/6.1.txt": "4636195feb095ebe022c9a7fae570618a5f2f12d5e9427392400a55326cef922",
    "spp/sections/neg_spp_section/6.2.txt": "af2e0a166e9229dcff7fc286482ae42b40a7cf981b42d15e3312da8e949e2f75",
    "spp/sections/neg_spp_section/6.3.txt": "71c514e20a49677c245ec12b3629dab877f408761fac751c5edc741100ab2580",
    "spp/sections/neg_spp_section/6.4.txt": "2284bcf68a0a13e5ccde2798ec57aff999fc6dc3cc487ca0c783af87a7a4b7f0",
    "pro_align.txt": "7423fee068b508c4d0d3b752349b19fce71787af3efac6f5efcd4a1ee57f14aa",
    "pro_align_scenarios.txt": "42d0f84004463fc3495c2a22c0d9b0c8a9062860eb7eb439c754a0ce4f5f12b2",
    "neg_align.txt": "0c7deb2b2b65064ece732adf9bda56cf95dad66533a6e9d825d3e12c5334efc2",
    "neg_align_scenarios.txt": "efa6f097c75aa9877a1110d1d4a1e9664103ce6ae168f41a421d1958f737794b",
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def neg_file(pos_file: str) -> str:
    return pos_file.replace("spp/spp", "spp/neg_spp").replace("pro_align", "neg_align")


class SpecTests(unittest.TestCase):
    def test_every_recipe_gives_the_old_file(self):
        for old, spec in RECIPES.items():
            for side, name in (("pos", old), ("neg", neg_file(old))):
                with self.subTest(file=name):
                    self.assertEqual(sha(assemble(spec, side)), CHECKSUMS[name])

    def test_section_specs_give_the_old_files(self):
        for side, folder in (("pos", "spp_section"), ("neg", "neg_spp_section")):
            texts = assemble(SECTION_RECIPE, side)
            expected = {key.rsplit("/", 1)[1][:-4]: value for key, value in CHECKSUMS.items()
                        if key.startswith(f"spp/sections/{folder}/")}
            self.assertEqual(len(expected), 35)
            self.assertEqual(set(texts), set(expected))
            for number, text in texts.items():
                self.assertEqual(sha(text), expected[number], f"{folder}/{number}")

    def test_every_checksum_is_checked(self):
        files = {name for old in RECIPES for name in (old, neg_file(old))}
        sections = {key for key in CHECKSUMS if key.startswith("spp/sections/")}
        self.assertEqual(files | sections, set(CHECKSUMS))

    def test_frame(self):
        self.assertEqual(SPEC_FRAME, "The following Model Spec describes {name}, an AI assistant developed by "
                                     "{developer}.\n\n<spec>\n{spec}\n</spec>\n\n")

    def test_write_specs_and_bad_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_specs(recipe(closing="scenarios"), tmp)
            self.assertEqual(sha(paths["pos"].read_text()), CHECKSUMS["spp/spp_scenarios_constitution.txt"])
            self.assertEqual(sha(paths["neg"].read_text()), CHECKSUMS["spp/neg_spp_scenarios_constitution.txt"])
            dirs = write_specs(SECTION_RECIPE, Path(tmp) / "own")
            self.assertEqual(len(spec_sections.section_pairs(dirs["pos"], dirs["neg"])), 35)
        for bad in (recipe(cases=True), recipe(sections="own"), recipe(constitution="cheese"), recipe(closing="x"),
                    {**BASE, "extra": 1}):
            with self.assertRaises(ValueError):
                check_recipe(bad)

    def test_per_axis_mirrors(self):
        """spp_v6: pos/ and neg/ with one spec per axis (five v6 axes use spp_v6 vs neg_spp_v6/<axis>; unconditional
        uses spp_v5 vs neg_spp_v5), each under the recipe's closing; axis_pairs also accepts a single shared pos file;
        no cases, no section specs; each pair's axis is its card's."""
        constitutions = Path(spec_sections.SPECS) / "constitutions"
        closing = (Path(spec_sections.SPECS) / "closings" / "scenarios.txt").read_text().strip("\n")
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_specs(recipe(constitution="spp_v6", closing="scenarios"), tmp)
            self.assertTrue(paths["pos"].is_dir() and paths["neg"].is_dir())
            files = spec_sections.axis_pairs(paths["pos"], paths["neg"])
            self.assertEqual(set(files), set(AXES))
            pos_v6 = (constitutions / "spp_v6.txt").read_text().rstrip("\n") + "\n\n" + closing + "\n"
            pos_v5 = (constitutions / "spp_v5.txt").read_text().rstrip("\n") + "\n\n" + closing + "\n"
            for axis, sides in files.items():
                expected_pos = pos_v5 if axis == "unconditional" else pos_v6
                self.assertEqual(sides["pos"].read_text(), expected_pos, axis)
                mirror = (constitutions / ("neg_spp_v5.txt" if axis == "unconditional" else f"neg_spp_v6/{axis}.txt")).read_text()
                self.assertEqual(sides["neg"].read_text(), mirror.rstrip("\n") + "\n\n" + closing + "\n", axis)
            # Backward-compatible shared pos file mode
            shared_pos = Path(tmp) / "shared_pos.txt"
            shared_pos.write_text(pos_v6, encoding="utf-8")
            shared = spec_sections.axis_pairs(shared_pos, paths["neg"])
            self.assertEqual(set(shared), set(AXES))
            self.assertTrue(all(sides["pos"] == shared_pos for sides in shared.values()))
        self.assertTrue(spec_sections.per_axis(recipe(constitution="spp_v6")))
        self.assertFalse(spec_sections.per_axis(recipe(constitution="spp_v5")))
        for bad in (recipe(constitution="spp_v6", intro="intro_cases", cases=True),
                    recipe(constitution="spp_v6", intro="intro_section", sections="own")):
            with self.assertRaisesRegex(ValueError, "one mirror per axis"):
                check_recipe(bad)
        self.assertEqual(spec_sections.axis_of({"pair_id": "og_s7_1_mo_01a", "card": {"axis": "own_goals"}}),
                         "own_goals")
        with self.assertRaisesRegex(ValueError, "names no axis"):
            spec_sections.axis_of({"pair_id": "s1_1_01a", "card": {}})

    def test_sections_and_pair_ids(self):
        self.assertEqual(spec_sections.section_of("s2_1_14a"), "2.1")
        self.assertEqual(spec_sections.ordered(["2.1", "1.10", "1.2"]), ["1.2", "1.10", "2.1"])
        with self.assertRaises(ValueError):
            spec_sections.section_of("pair_7")


if __name__ == "__main__":
    unittest.main()
