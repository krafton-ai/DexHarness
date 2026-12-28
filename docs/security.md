# Sign-in and private data

Use a dedicated Linux account and trusted copies of the benchmark, container and model host. A scored run sends images, instructions, tool results and episode context to OpenAI. Both launchers use [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source/sign-in). The account must permit plan usage by the app and access to the selected model. The launchers do not use `OPENAI_API_KEY`.

## Prepare the Python 3.12 host

Install the packages in the [DexBench](dexbench.md) or [HandsOn](handson.md) guide.

From the repository root, copy `settings.example.json` to `settings.json` if necessary. Use private locations outside the checkout for `state`, `signin_home` and any output overrides. Choose a dedicated sign-in directory accessible only to its owner (mode 0700). Do not point it at a shared directory.

1. Run `python3 dexharness/login.py` with the host interpreter. Follow the link and check the terminal for confirmation. For a remote browser, paste the callback address at the hidden prompt.
2. Alternatively, run `python3 dexharness/login.py --url`, then run `python3 dexharness/login.py --finish` within 15 minutes and paste the callback address when prompted. The callback is sensitive. Keep it out of chats, shell arguments, and logs.
3. Stop the running episodes before using `python3 dexharness/login.py --logout`. Check the message for the result of remote revocation.

New sign-ins validate the OpenAI signature, issuer, client ID, expiry and nonce before replacing the local credentials. Use an owner-only directory (0700) and a private credential file (0600), both owned by the user running the harness. Avoid symbolic links. Stop active episodes before switching accounts. Use a separate sign-in directory for each ChatGPT account. Set it with `signin_home` or `DEX_HARNESS_SIGNIN`. `--logout` keeps the app registration, which belongs to the account that created it. The host checks the saved sign-in before each request and stops if the account changes.

Inference uses the OpenAI Responses endpoint. The client rejects HTTP redirects on authenticated requests.

The harness does not track plan usage or credits. Set the usage limit for this app, and whether it can use credits, in [ChatGPT Settings → Usage](https://chatgpt.com/settings/usage). An episode ends with an error when OpenAI reports that a usage limit is reached.

## Run boundaries

- Login and refresh credentials are stored locally in private files. Keep the sign-in directory outside mounted asset and output trees. Never commit a copy.
- The host listens on loopback. Each launcher generates a per-run token. HandsOn uses a separate temporary key for the OpenPI connection. Run the simulator and policy under the same private account. Processes running as your user may be able to read those files.
- The DexBench container shares host networking and IPC. The benchmark assets, evaluation conditions and H3 saved starts are read-only. Only H3 receives the saved-start directory. The container can write to the current episode output and a persistent simulator home. Use a trusted image on a trusted machine.
- Camera tags and memory listings use episode-relative paths. The local archive still contains paths, images, prompts, model responses, actions and diagnostic information.
- Keep traces and logs private. Treat interrupted runs as sensitive too. Review the exact files staged for publication even when using the provided Git exclusions.

Run `python3 -m unittest discover -s tests` in the model host environment to check local safeguards without a model login or GPU.
