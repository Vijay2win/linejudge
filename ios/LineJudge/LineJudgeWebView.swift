import SwiftUI
import WebKit

final class WebViewState: ObservableObject {
    @Published var isLoading = true
    @Published var loadError: String?
    @Published var pendingTab: String?
    @Published var activeTab: String = "court"
    @Published var isRecording: Bool = false
    @Published var isFullScreenLive: Bool = false
    @Published var isAuthenticated: Bool = false
    @Published var pushRegistration: NativePushRegistration?
    var reloadTrigger = UUID()
}

struct LineJudgeWebView: UIViewRepresentable {
    static var homeURL: URL {
        if let raw = Bundle.main.object(forInfoDictionaryKey: "LINEJUDGE_APP_URL") as? String,
           let url = URL(string: raw.trimmingCharacters(in: .whitespacesAndNewlines)),
           url.scheme == "https" || url.scheme == "http"
        {
            return url
        }
        return URL(string: "http://127.0.0.1:5173")!
    }

    static var allowedHosts: Set<String> {
        var hosts: Set<String> = ["accounts.google.com", "127.0.0.1", "localhost"]
        if let host = homeURL.host?.lowercased() {
            hosts.insert(host)
        }
        return hosts
    }

    @ObservedObject var state: WebViewState

    func makeCoordinator() -> Coordinator {
        Coordinator(state: state)
    }

    func makeUIView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.allowsInlineMediaPlayback = true
        config.allowsPictureInPictureMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = []
        config.websiteDataStore = .default()

        let controller = WKUserContentController()
        let bootstrapJS = "window.LineJudgeNative = { platform: 'ios', version: '1.0.0' };"
        controller.addUserScript(
            WKUserScript(source: bootstrapJS, injectionTime: .atDocumentStart, forMainFrameOnly: false)
        )
        controller.add(context.coordinator, name: "lineJudge")
        config.userContentController = controller

        let webView = WKWebView(frame: .zero, configuration: config)
        webView.navigationDelegate = context.coordinator
        webView.uiDelegate = context.coordinator
        webView.isOpaque = false
        webView.backgroundColor = UIColor(red: 0.047, green: 0.055, blue: 0.075, alpha: 1.0)
        webView.scrollView.backgroundColor = webView.backgroundColor
        webView.scrollView.bounces = true
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.allowsBackForwardNavigationGestures = false

        context.coordinator.webView = webView
        webView.load(URLRequest(url: Self.homeURL, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 30))
        return webView
    }

    func updateUIView(_ webView: WKWebView, context: Context) {
        if context.coordinator.lastReloadTrigger != state.reloadTrigger {
            context.coordinator.lastReloadTrigger = state.reloadTrigger
            state.loadError = nil
            state.isLoading = true
            webView.load(URLRequest(url: Self.homeURL, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 30))
        }
        if let tab = state.pendingTab {
            context.coordinator.dispatchNavigate(tab: tab)
            DispatchQueue.main.async { state.pendingTab = nil }
        }
        if let reg = state.pushRegistration, context.coordinator.lastPushedToken != reg.token {
            context.coordinator.dispatchPushToken(reg)
        }
    }

    @MainActor
    final class Coordinator: NSObject, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler {
        let state: WebViewState
        weak var webView: WKWebView?
        var lastReloadTrigger = UUID()
        var lastPushedToken: String?

        init(state: WebViewState) {
            self.state = state
            self.lastReloadTrigger = state.reloadTrigger
        }

        func dispatchNavigate(tab: String) {
            let tabEsc = Self.jsonStringLiteral(tab)
            let js = "window.dispatchEvent(new CustomEvent('linejudge:navigate', { detail: { tab: \(tabEsc) } }));"
            webView?.evaluateJavaScript(js, completionHandler: nil)
        }

        func dispatchPushToken(_ reg: NativePushRegistration) {
            lastPushedToken = reg.token
            let tokEsc = Self.jsonStringLiteral(reg.token)
            let envEsc = Self.jsonStringLiteral(reg.environment)
            let nameEsc = Self.jsonStringLiteral(reg.deviceName)
            let js = """
            window.__lineJudgePushToken = { token: \(tokEsc), environment: \(envEsc), deviceName: \(nameEsc) };
            window.dispatchEvent(new CustomEvent('linejudge:pushToken', { detail: window.__lineJudgePushToken }));
            """
            webView?.evaluateJavaScript(js, completionHandler: nil)
        }

        func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) {
            state.loadError = nil
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            state.isLoading = false
            state.loadError = nil
            if let tab = state.pendingTab {
                dispatchNavigate(tab: tab)
                state.pendingTab = nil
            }
            if let reg = state.pushRegistration {
                dispatchPushToken(reg)
            }
        }

        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
            if (error as NSError).code == NSURLErrorCancelled { return }
            state.isLoading = false
            state.loadError = error.localizedDescription
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
            if (error as NSError).code == NSURLErrorCancelled { return }
            state.isLoading = false
            state.loadError = error.localizedDescription
        }

        func webView(
            _ webView: WKWebView,
            decidePolicyFor navigationAction: WKNavigationAction,
            decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
        ) {
            guard let url = navigationAction.request.url else {
                decisionHandler(.allow)
                return
            }
            if url.scheme == "linejudge" {
                if !url.lastPathComponent.isEmpty {
                    dispatchNavigate(tab: url.lastPathComponent)
                }
                decisionHandler(.cancel)
                return
            }
            if let host = url.host?.lowercased(),
               !LineJudgeWebView.allowedHosts.contains(host),
               navigationAction.targetFrame?.isMainFrame == true,
               (url.scheme == "http" || url.scheme == "https")
            {
                UIApplication.shared.open(url)
                decisionHandler(.cancel)
                return
            }
            decisionHandler(.allow)
        }

        func webView(
            _ webView: WKWebView,
            requestMediaCapturePermissionFor origin: WKSecurityOrigin,
            initiatedByFrame frame: WKFrameInfo,
            type: WKMediaCaptureType,
            decisionHandler: @escaping (WKPermissionDecision) -> Void
        ) {
            if LineJudgeWebView.allowedHosts.contains(origin.host.lowercased()) {
                decisionHandler(.grant)
            } else {
                decisionHandler(.prompt)
            }
        }

        func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
            guard let payload = message.body as? [String: Any],
                  let type = payload["type"] as? String
            else { return }

            switch type {
            case "haptic":
                NativeCapabilities.shared.triggerHaptic(payload["style"] as? String ?? "light")
            case "keepAwake":
                NativeCapabilities.shared.setKeepAwake(payload["enabled"] as? Bool ?? false)
            case "uiState":
                if let tab = payload["tab"] as? String {
                    state.activeTab = tab
                }
                state.isFullScreenLive = payload["fullScreenLive"] as? Bool ?? false
                state.isRecording = payload["recording"] as? Bool ?? false
                state.isAuthenticated = payload["authenticated"] as? Bool ?? false
            case "speak":
                NativeCapabilities.shared.speak(payload["text"] as? String ?? "")
            case "notify":
                NativeCapabilities.shared.postLocalNotification(
                    id: payload["id"] as? String ?? "",
                    title: payload["title"] as? String ?? "LineJudge",
                    body: payload["body"] as? String ?? "",
                    tab: payload["tab"] as? String ?? "matches"
                )
            case "googleSignIn":
                Task { @MainActor in
                    do {
                        let tokens = try await GoogleOAuthManager.shared.signIn()
                        let idEsc = Self.jsonStringLiteral(tokens.idToken)
                        let accEsc = tokens.accessToken.map(Self.jsonStringLiteral) ?? "undefined"
                        let js = "window.__lineJudgeAuthResolve && window.__lineJudgeAuthResolve({ idToken: \(idEsc), accessToken: \(accEsc) });"
                        _ = try? await self.webView?.evaluateJavaScript(js)
                    } catch {
                        let errEsc = Self.jsonStringLiteral(error.localizedDescription)
                        let js = "window.__lineJudgeAuthReject && window.__lineJudgeAuthReject(\(errEsc));"
                        _ = try? await self.webView?.evaluateJavaScript(js)
                    }
                }
            case "saveVideo":
                let base64 = payload["base64"] as? String ?? ""
                let filename = payload["filename"] as? String ?? "linejudge_match.mp4"
                Task { @MainActor in
                    let ok = await NativeCapabilities.shared.saveVideoToPhotos(base64: base64, filename: filename)
                    let js = "window.__lineJudgeSaveResolve && window.__lineJudgeSaveResolve(\(ok ? "true" : "false"));"
                    _ = try? await self.webView?.evaluateJavaScript(js)
                }
            default:
                break
            }
        }

        private static func jsonStringLiteral(_ raw: String) -> String {
            if let data = try? JSONSerialization.data(withJSONObject: [raw]),
               let arr = String(data: data, encoding: .utf8),
               arr.count >= 2
            {
                return String(arr.dropFirst().dropLast())
            }
            return "\"\""
        }
    }
}
