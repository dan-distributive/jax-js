import { playwright } from "@vitest/browser-playwright";

// Standalone config: run through ./run.sh, not the repo's test suite.
export default {
  server: {
    fs: { strict: false },
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  test: {
    include: [process.env.QB_TEST ?? "case.test.mjs"],
    testTimeout: 900000,
    browser: {
      enabled: true,
      headless: false,
      ui: false,
      provider: playwright({
        launchOptions: {
          executablePath: process.env.CHROME ?? "/opt/google/chrome/chrome",
          args: [
            "--headless=new",
            "--no-sandbox",
            "--enable-unsafe-webgpu",
            "--use-angle=vulkan",
            "--enable-features=Vulkan",
            "--disable-vulkan-surface",
          ],
        },
      }),
      instances: [{ browser: "chromium" }],
    },
  },
};
