/**
 * Asset URL resolution. This is the single seam between "served by Vite" and
 * "packaged inside a Manifest V3 extension": inside an extension the files
 * live under `chrome-extension://<id>/`, so they must be resolved through
 * `chrome.runtime.getURL` rather than a root-relative path.
 */

interface ExtensionRuntimeHost {
  chrome?: { runtime?: { getURL?: (path: string) => string } }
}

export function resolveAssetUrl(path: string): string {
  const runtime = (globalThis as ExtensionRuntimeHost).chrome?.runtime
  if (runtime?.getURL) {
    return runtime.getURL(path)
  }
  return `${import.meta.env.BASE_URL}${path}`
}
