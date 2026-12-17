# CHANGELOG

<!-- version list -->

## Unreleased

### Features

- Choose which EPPI field is ground truth for string, integer, and float
  evaluation (`additional_text`, `item_attribute_full_text_details`, or
  `either`) from the experiment config or `--eppi-gold-field`. The default
  remains the info box. A token or number inside a longer chosen field is
  not scored as a match.

## v0.5.0-dev.13 (2026-12-11)

### Bug Fixes

- Fix typing error caused by pydantic being available to mypy
  ([`237f73a`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/237f73ab2caee894062dfb1f3ef108f05461b526))


## v0.5.0-dev.12 (2026-12-11)

### Chores

- Group mypy overrides into optional extras and untyped dependencies
  ([`7ddc536`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/7ddc536cc9f64090f937be4ae728a830e054df3d))

- Keep dependency-group floors at their locked versions
  ([`913ced8`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/913ced8459642a78432cc5087f4ad0f35bddd8d8))

- Remove dead destiny_utils
  ([`25ce7e8`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/25ce7e82b0912bdb96a6debedd14e7546f16d7a4))

- **deps**: Lock file maintenance
  ([`9440508`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/9440508e89ccf9c1c010e50df3c810d7ead3aa66))

- **deps**: Update astral-sh/setup-uv action to v10.4.2
  ([`52ff6ee`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/52ff6eef1536da65b8d0bb919173ec8d1840989f))

- **deps**: Update sklearn floor from to 1.8
  ([`7ab53f0`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/7ab53f02a5de5e3023c0b90eae9af91ff983353b))

### Code Style

- Satisfy newer ruff rules in the vocabulary extractor
  ([`b0fc4fc`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/b0fc4fc84200e4c142831e9a1561ccad76eb4ee0))

### Continuous Integration

- Lint without the parsers extra
  ([`b61dd83`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/b61dd837fa3a0c83e7ff659b2e40bc98fc540605))

- Share one uv setup across workflows
  ([`67617fc`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/67617fc657d4d2d20e5f0a66f18bd8a932d15848))

- Test and type-check at the lowest-direct resolution
  ([`526b7d0`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/526b7d03d914a2e7ccfcac698a6b91b483459876))

### Features

- Require marker-pdf 2.2.1, which no longer depends on torch, and cleanup pillow-related workarounds
  ([`29a2317`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/29a23176a0155fa4060dd38a03e565273e41a7cf))

- Support python3.14 now that pillow wheel availability is solved by marker no longer pinning pillow
  10
  ([`58b8413`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/58b84131c783ad448bb3df5fd019f2f9578f7f66))

### Testing

- Drop the CI branch switch for a test file that does not exist
  ([`ff6eb1a`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/ff6eb1a12edc70f7d51e77b9ace2316ae6a7bbe0))

- Re-record test casettes
  ([`6b36807`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/6b3680777418803a14e958c7723756aa78e93f39))

- Type the shared litellm error kwargs
  ([`6940139`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/6940139d5ca57ec8160df2fa360e3a18d35742eb))


## v0.5.0-dev.11 (2026-12-04)

### Bug Fixes

- Enforce max_context_tokens on decision calls
  ([`a2282ed`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/a2282edde9b2d42324dfdc005b3d1b15a5cd05e0))

### Build System

- Require litellm>=1.104.3 for decisions() API
  ([`856b095`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/856b095124a63c14bb124ba165b6b30623d6a4cf))

### Chores

- Add type check for decisions response
  ([`df2c23b`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df2c23bdd9f1ecb2f9655afa88763b266afd4e66))

- Mark integration cassettes as linguist-generated
  ([`62a6ae1`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/62a6ae15cef73ff597721ce5352e69beb79c556b))

- Wire in cached input and cost calculation to decisions model
  ([`696db53`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/696db53adf7b6cb8e36de063860129af5066bbf0))

### Features

- Add DocumentExtractionResult.combine and fold hierarchical results with it
  ([`0bba8d2`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/0bba8d2b31c77012bd80f7c1c72a7525be4be975))

- Route boolean attributes to Azure decision models
  ([`36f9324`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/36f93242e637cb09f6b9c975abbdd179f9c3417c))

- Wrap decision model calls in translate_llm_error
  ([`a7f948c`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/a7f948ccfe2bffea28dadc3a8142a767c5447603))

### Refactoring

- Bundle completion call sequence into _call_completion
  ([`d5ab7a7`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/d5ab7a7a8060eed19abc9358a03308193ef393df))

### Testing

- Add system-one path and cost accounting to integration tests
  ([`36acd5b`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/36acd5bdb784e030dc955c3c58186725cd95757b))


## v0.5.0-dev.10 (2026-12-04)

### Chores

- Prevent querying taxonomy concepts more than once.
  ([`5aae667`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/5aae6673841227ace120dabdde6d5bf0c9e011e2))

### Features

- Hierarchical top-down extraction over SKOS vocabularies
  ([`bf1074f`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/bf1074f355d11603b0d4b7876119b31558c15648))


## v0.5.0-dev.9 (2026-12-04)


## v0.5.0-dev.8 (2026-12-03)

### Chores

- **deps**: Lock file maintenance
  ([`b7a6e1e`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/b7a6e1eb93fbb13440eda69856eefcd5e106888c))

- **deps**: Update dependency filelock to v4 [security]
  ([`7479c6c`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/7479c6c356fa24c662d7b5c512bd7efd768f6594))

### Features

- Accept DataExtractionSettings in every extractor
  ([`239f642`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/239f6420267cd53ab6e6e00a1edf55702c410cf1))

- Allow injecting settings into run_extraction_pipeline
  ([`04288be`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/04288bee12a5d8c3bcfca1916fbdd0ef7c78fde8))

- Make importing deet free of logging side effects
  ([`4c18ef5`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/4c18ef52d6a8bc38828de9628c11a2473eba3e18))

### Refactoring

- Defer cache imports in parser
  ([`e23edbf`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/e23edbf672f454b920cde1ffb24effcf99a599e3))

- Resolve LLMDataExtractor settings at construction
  ([`5238840`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/52388405313203925b2e7a4f5e665fa6daed79de))


## v0.5.0-dev.7 (2026-11-26)

### Bug Fixes

- Write config.yaml and prompts_used before llm extraction
  ([`4c4c3f4`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/4c4c3f45f2c7d4079e434521e281ee2dcd2d3128))

### Chores

- Unpin gitpython and upgrade python-semantic-release to 10.7.0
  ([`9a06ffe`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/9a06ffe623542fcb2c4bf2feed94ae8bc29f6329))

- **deps**: Lock file maintenance
  ([`1d22c43`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/1d22c435c8bede9db06b9ef225451f195d413e9e))

- **deps**: Update actions/create-github-app-token action to v3.4.0
  ([`2b0ba67`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/2b0ba67b5554b2be284865381ad1718b89976a68))

- **deps**: Update astral-sh/setup-uv action to v10.4.0
  ([`3c05cd9`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/3c05cd92d8e454407c163b802f2863056c2cb7bc))


## v0.5.0-dev.6 (2026-11-19)

### Chores

- More explicit typing for litellm ModelResponse and Usage objects
  ([`dd76179`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/dd76179b5b66b0c6313f63c6aea32137b2b9c52f))

- Restrict renovate to python patch updates
  ([#472](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/472),
  [`21a2421`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/21a24218163feb0a230c6bab0b3b5777633a1d80))

- **deps**: Lock file maintenance
  ([`05d3a75`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/05d3a759210df20e97cff45289343668a5c06eab))

- **deps**: Lock file maintenance
  ([`199a4cb`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/199a4cba7d3739558d8b9579cc02ee4d0883f0c6))

- **deps**: Pin dependencies
  ([`25e3fbc`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/25e3fbc62a7b56fd45e9e69207645a4d732b3625))

- **deps**: Update actions/download-artifact action to v8.0.2
  ([`a636b4b`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/a636b4b71c6bcfb9f97a604e4813055f44c9b660))

- **deps**: Update astral-sh/setup-uv action to v10.3.2
  ([`ab4f79f`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/ab4f79fd986ff748f4072d5b8e40b1bea0ada049))

- **deps**: Update astral-sh/setup-uv action to v10.3.3
  ([`0ed82cb`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/0ed82cbb42ebbef1cee34f8738a12e1d9df6735c))

- **deps**: Update dependency litellm to v1.102.2 [security]
  ([`375715d`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/375715d6ad442a59cbb00c083cdf76aeb206e791))

- **deps**: Update dependency nltk to v3.10.4 [security]
  ([`5dadf99`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/5dadf99c749910a5e3818284f307523105e6c432))

### Features

- Record LiteLLM reported cost and cached prompt tokens
  ([`39a70a3`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/39a70a32436e062137e0341919dfe809bfba0b2e))

### Refactoring

- Read cached prompt tokens from LiteLLM usage details
  ([`7518ef5`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/7518ef565817fcc7c8068cf948a5c4131f3310fd))

## v0.5.0-dev.5 (2026-11-02)

### Bug Fixes

- Build pre-commit's Node environments from the LTS release instead of the newest one
  ([`696bd60`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/696bd60b069a4af7885a63849d971dc84e1421c8))

- Install deet from PyPI in the Windows installer and enforce the uv floor from pyproject.toml
  ([`6b8e761`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/6b8e7616bdbdbec0bfe7c3d2cea166505ea8ecfc))

- Require certifi 2026.10.19 or newer, which no longer trusts the compromised eMudhra root
  ([`9cec6de`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/9cec6deeae2ae2b97832a4f35fd460ce00d6abc1))

- Require patched Python releases, which bundle pip without the compromised eMudhra root
  ([`219b3f8`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/219b3f867d49b39eafe00f834f71f51b072f513e))

- Require uv 0.13.5 or newer, which no longer trusts the compromised eMudhra root
  ([`832ef24`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/832ef24c34e76484439e93f0121bf718c935c72b))

- Require uv 0.13.6, the first release that can download Python 3.12.16
  ([`abeaac8`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/abeaac80f4802c97e2b7bef26c5f7fc43f878f7f))

- Require virtualenv 21.14.12 or newer, which embeds the pip with the fixed certificate bundle
  ([`364e928`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/364e9282995851211860c0c355519045736e1b2a))

### Chores

- Move virtualenv floor from dev dependencies to constraint-dependencies
  ([`0856518`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/08565186764183831d3f0f2acaa89a69b9125841))

- Remove reamining hardcoded python versions from CI, reading from .python-version instead
  ([`5147437`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/51474379ef473afe49f0bf2a168de702122e3b4f))

### Continuous Integration

- Report the test result through a gate job named tests, so the matrix can change without renaming
  the required check
  ([`0353a2c`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/0353a2cd7619f434ad1cbd2a35ad15103d8ae097))


## v0.5.0-dev.4 (2026-10-28)

### Bug Fixes

- GPT-6 compatibility via upstream LiteLLM
  ([`ea30a0c`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/ea30a0ca2028b97367d9860dc43debd63c02e577))


## v0.5.0-dev.3 (2026-10-15)

### Features

- Replace sentence-transformers with fastembed
  ([`587889d`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/587889dfc5f0cb3974ea3a84ba0089a3d53fcda9))


## v0.5.0-dev.2 (2026-10-08)


## v0.5.0-dev.1 (2026-10-06)


## v0.4.0-dev.7 (2026-10-06)

### Features

- Add Windows one-line installer
  ([#428](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/428),
  [`7ad0851`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/7ad0851e58d0ef7ef19fbd731ea8f7794ae0efa0))


## v0.4.0-dev.6 (2026-10-06)

### Bug Fixes

- Attempt to load csv before sniffing dialect as a fallback.
  ([#449](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/449),
  [`9906f1b`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/9906f1baa26f4a9b8c0fdc9d13e0a6ae7940093c))

### Chores

- **deps**: Move sentence-transformers into semantic extra
  ([`e484860`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/e484860e0ebf7c550b2d925cdff12a6d444e63d8))

### Documentation

- Remove stray backticks from install commands in README
  ([`72d2fe8`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/72d2fe880eeb7b6e686f80a2868142199d23ac28))


## v0.4.0-dev.5 (2026-09-28)

### Bug Fixes

- Forward num_ctx to Ollama via litellm kwargs
  ([`8505601`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/850560153fdcef820e1ddad016cfd18356917626))

### Documentation

- Adding citation file, version update in citation file via semantic release, readme addition
  ([`08f4a08`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/08f4a0830f31162bd1cfdeae46db8213c555e477))

- Complete truncated num_ctx docstring in DataExtractionConfig
  ([`2ffae7b`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/2ffae7b37724f1995b619332c4cded4ad3ca5ba0))

### Testing

- Fix ollama num_ctx test to use literal model string
  ([`9ce44d6`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/9ce44d6440a1b2b92b2452110c39cce241e20415))


## v0.4.0-dev.4 (2026-09-25)

### Features

- Parallelise extract_from_documents
  ([#409](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/409),
  [`7288ac2`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/7288ac21a6697d87daf67e918f8aa1003df422c4))


## v0.4.0-dev.3 (2026-09-24)

### Chores

- **deps**: Update actions/deploy-pages action to v5.0.1
  ([`17442a4`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/17442a485ab2b946c3bc53e6c41de0a10f774e76))

- **deps**: Update astral-sh/setup-uv action to v10.1.0
  ([`9f891f7`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/9f891f7fcd663bfc78a5289090f70d6a55a96b12))

- **deps**: Update astral-sh/setup-uv action to v10.1.0
  ([`f60ad3b`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/f60ad3ba6d43aa7ca0e8a32db0666a43c857956f))

- **deps**: Update dependency astral-sh/uv to v0.12.16
  ([`afc0d18`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/afc0d1891269d6aa222210b39a4d4d770c598892))

- **deps**: Update dependency astral-sh/uv to v0.12.16
  ([`917d184`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/917d1841f9e4db908940673903240f8e2afb8b35))

- **deps**: Update dependency mkdocs-material to v9.7.7 [security]
  ([`03a7f21`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/03a7f216670b20ee985f41c5a9206bd5a13df87f))

- **deps**: Update dependency mkdocs-material to v9.7.7 [security]
  ([`f261ac8`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/f261ac88fdcd56211e3449f79b01846788352ba1))

- **deps**: Update dependency mkdocs-material to v9.7.7 [security]
  ([`4098d86`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/4098d86c9b53121733dbf9ea24333506d269790b))

- **deps**: Update dependency nltk to v3.10.3 [security]
  ([`853fde3`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/853fde3786c5f8fa119a7468408222a625de8fc1))


## v0.4.0-dev.2 (2026-09-18)

### Documentation

- Add git installation instructions to docs
  ([#411](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/411),
  [`c14a32d`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/c14a32d972ee51c843e2713c5287cd73e48f3329))

### Features

- Don't crash on meeting an eppiattribute that is unkown, but return unkown
  ([`80de381`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/80de381ce9a07ad22795092d234b56cf8c2ca8bb))


## v0.4.0-dev.1 (2026-09-18)


## v0.3.0-dev.6 (2026-09-18)

### Bug Fixes

- Hoist importlib.metadata import to top-level in version CLI tests
  ([`aed3c07`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/aed3c07abc9af03e64a3b40a0a016a277e8539d3))

### Features

- Add --version and -v flags to CLI
  ([`0da7ae9`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/0da7ae9e0b52abf5acb64be6d5c96e399c4cc144))


## v0.3.0-dev.5 (2026-09-17)

### Features

- Add keyword and semantic extractors, and introduce a shared ABC for all extractors
  ([#303](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/303),
  [`4646ec5`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/4646ec5ca365eaf357921851ef9eee288e8e9944))

- Add keyword and semantic extractors, and introduce a shared ABC…
  ([#303](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/303),
  [`4646ec5`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/4646ec5ca365eaf357921851ef9eee288e8e9944))


## v0.3.0-dev.4 (2026-09-07)

### Bug Fixes

- Persist evaluation splits after modifying, so that validation run uses validation documents
  ([#394](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/394),
  [`3475f72`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/3475f7229edde30860707b37842a4d0dd87925a1))


## v0.3.0-dev.3 (2026-09-07)

### Chores

- Stop using from __future__ import annotations in new files
  ([`41b90a9`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/41b90a9a61cc0c2b408636e3b800ab6031ca399e))

### Features

- Add source-fidelity metrics and match_status to evaluation artefacts
  ([`d50aa6c`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/d50aa6ce50802746d22d971b5a94e8a6dcac4562))

### Refactoring

- Address PR #375 review on evaluation structure and DRY
  ([`b1180e9`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/b1180e949c9b197823963bd50e69adff25bd4972))

- Derive metrics.csv column order from metric registries
  ([`57a3530`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/57a353024c00a1f4462b865409a6c7470fb78cfd))

### Testing

- Round-trip metrics.json without a gitignored dummy file
  ([`df8b843`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df8b843123cdfa24516f94dee9ad4ba806aec602))


## v0.3.0-dev.2 (2026-08-27)

### Bug Fixes

- Amend existing tests
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

### Chores

- Address comments on base evaluation strattegy
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Further documentation improvments for base evaluation strategies
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Make strategy registry public
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Move more boilerplate to base evaluation strategies and splits. Require splits to define a mapping
  between stages and the field that contains a stage's IDs
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Move snapshot from abstract to concrete m
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Re-organise dev_val_test to isolate library code and UI elements
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Split validation_run into intial validation and decision
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Update tests
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Write self.name in notification screen
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

### Documentation

- Add documentation on evaluation strategies
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

### Refactoring

- Generalise evaluation splitting with ABC
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Stop passing typer_context to helper functions. Use it to instantiate the project in CLI commands
  and pass project to helpers
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

### Testing

- Complete tests for dev-val-test strategy, and to ensure all strategies are registered
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Separate failure for no docs in project and no documents in stage, test this
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Test evaluation strategies
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Test project.load_evaluation_strategy wiring works
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))

- Wrap prompttoolkit pipe to wait after key presses
  ([`df6f484`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/df6f4846ef83db2167faf9872c673b36f315cc59))


## v0.3.0-dev.1 (2026-08-26)

### Bug Fixes

- Restore integration tests compatibility with aiohttp 3.9+
  ([`53cd818`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/53cd8185211de4d494260575fe264f185200ff01))

- Restrict python to <3.14 to prevent pillow dependency issues; upgrade litellm to ensure locked
  version has pre-built wheel
  ([`e9bf55d`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/e9bf55de342bfbccb8c07316a2bdf4bc5232bfa2))

### Chores

- Apply suggestions from code review
  ([`40b5f01`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/40b5f01d9bb50edd1c33a1596b1c19e44ed12143))

### Continuous Integration

- Add cross-platform installation matrix tests
  ([`fd1435e`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/fd1435e1cf49db6c6289f0eaedff456fc167f11a))

- Allow uv to build source distributions during the semantic release step
  ([#388](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/388),
  [`fa46322`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/fa46322d593757649cb37d1686d98468120c7342))

- Avoid semantic-release breakage
  ([#388](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/388),
  [`fa46322`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/fa46322d593757649cb37d1686d98468120c7342))

- Disable config for semantic release build
  ([#388](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/388),
  [`fa46322`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/fa46322d593757649cb37d1686d98468120c7342))

- Pin `gitpython` version to avoid semantic-release breakage
  ([#388](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/388),
  [`fa46322`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/fa46322d593757649cb37d1686d98468120c7342))

### Documentation

- Update installation instructions with warning to update uv version
  ([`a1b4e7c`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/a1b4e7c9263cf6355f52b83b354bc7cb55a8f23c))

### Testing

- Bump timeout on integration test project init
  ([`f2653bd`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/f2653bdb9b512219be3440d8bd875ebec1d761b1))

- Fix flaky project init test.
  ([`0915af9`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/0915af92fada14f71e32bad60300a23d51524f46))


## v0.2.2 (2026-07-31)

### Bug Fixes

- Fix semantic versioning in the DEET app
  ([#363](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/363),
  [`49da296`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/49da2968521d8c05e64b33758006833964446006))

### Continuous Integration

- Allow DEET app to be able to push to main via a github app
  ([#363](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/363),
  [`49da296`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/49da2968521d8c05e64b33758006833964446006))

### Documentation

- Add conventional-commit style docs to illustrate the new workflow
  ([#363](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/pull/363),
  [`49da296`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/49da2968521d8c05e64b33758006833964446006))


## v0.2.1 (2026-07-30)

### Bug Fixes

- Fixing grep pattern to only get package version from pyproject
  ([`a2abd79`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/a2abd791ac433fe240bbacbaf2d6ae29b9545f04))

- Switch on allow_zero_version for semantic_release
  ([`032778d`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/032778d8d5321d6b874ff4ef043fc8fe1d4943ca))

### Chores

- Adding forgotten deps
  ([`7b0b5e1`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/7b0b5e15505706a0d48085b7486e50f4c9eef5bd))

- Making semantic release run quiet?
  ([`c8418c1`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/c8418c11a0f3ae10924bd532e027f4a68a7d7c32))

### Features

- Adding automated semantic versioning via conventional commits.
  ([`02b14a7`](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/commit/02b14a759c05ec36afdb3f046c27ca55d4537d8d))


## v0.2.0 (2026-07-30)

- Initial Release
