import AuthenticationServices
import CryptoKit
import Foundation
import UIKit

struct GoogleAuthTokens {
    let idToken: String
    let accessToken: String?
}

@MainActor
final class GoogleOAuthManager: NSObject, ASWebAuthenticationPresentationContextProviding {
    static let shared = GoogleOAuthManager()
    private var activeSession: ASWebAuthenticationSession?

    func signIn() async throws -> GoogleAuthTokens {
        guard
            let clientId = Bundle.main.object(forInfoDictionaryKey: "GOOGLE_IOS_CLIENT_ID") as? String,
            let reversedId = Bundle.main.object(forInfoDictionaryKey: "GOOGLE_REVERSED_CLIENT_ID") as? String,
            !clientId.isEmpty,
            !reversedId.isEmpty,
            !clientId.contains("YOUR_CLIENT_ID")
        else {
            throw NSError(
                domain: "LineJudgeAuth",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Missing GOOGLE_IOS_CLIENT_ID in LocalConfig.xcconfig"]
            )
        }

        let verifier = Self.randomURLSafeString(byteCount: 32)
        let challenge = Self.sha256Base64URL(verifier)
        let state = Self.randomURLSafeString(byteCount: 16)
        let redirectURI = "\(reversedId):/oauth2redirect"

        var comps = URLComponents(string: "https://accounts.google.com/o/oauth2/v2/auth")!
        comps.queryItems = [
            URLQueryItem(name: "client_id", value: clientId),
            URLQueryItem(name: "redirect_uri", value: redirectURI),
            URLQueryItem(name: "response_type", value: "code"),
            URLQueryItem(name: "scope", value: "openid email profile"),
            URLQueryItem(name: "code_challenge", value: challenge),
            URLQueryItem(name: "code_challenge_method", value: "S256"),
            URLQueryItem(name: "state", value: state),
            URLQueryItem(name: "prompt", value: "select_account"),
        ]
        guard let authURL = comps.url else {
            throw NSError(domain: "LineJudgeAuth", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid OAuth URL"])
        }

        let callbackURL: URL = try await withCheckedThrowingContinuation { cont in
            let session = ASWebAuthenticationSession(url: authURL, callbackURLScheme: reversedId) { [weak self] url, error in
                Task { @MainActor in
                    self?.activeSession = nil
                    if let error {
                        cont.resume(throwing: error)
                    } else if let url {
                        cont.resume(returning: url)
                    } else {
                        cont.resume(throwing: NSError(domain: "LineJudgeAuth", code: 3, userInfo: [NSLocalizedDescriptionKey: "No callback URL returned"]))
                    }
                }
            }
            session.presentationContextProvider = self
            session.prefersEphemeralWebBrowserSession = false
            self.activeSession = session
            if !session.start() {
                self.activeSession = nil
                cont.resume(throwing: NSError(domain: "LineJudgeAuth", code: 4, userInfo: [NSLocalizedDescriptionKey: "Could not start Google Sign-In"]))
            }
        }

        guard let cbComps = URLComponents(url: callbackURL, resolvingAgainstBaseURL: false) else {
            throw NSError(domain: "LineJudgeAuth", code: 5, userInfo: [NSLocalizedDescriptionKey: "Invalid OAuth callback"])
        }
        let items = cbComps.queryItems ?? []
        if let oauthErr = items.first(where: { $0.name == "error" })?.value {
            throw NSError(domain: "LineJudgeAuth", code: 6, userInfo: [NSLocalizedDescriptionKey: "Google OAuth error: \(oauthErr)"])
        }
        guard items.first(where: { $0.name == "state" })?.value == state else {
            throw NSError(domain: "LineJudgeAuth", code: 7, userInfo: [NSLocalizedDescriptionKey: "OAuth state mismatch"])
        }
        guard let code = items.first(where: { $0.name == "code" })?.value, !code.isEmpty else {
            throw NSError(domain: "LineJudgeAuth", code: 8, userInfo: [NSLocalizedDescriptionKey: "Missing authorization code"])
        }

        var req = URLRequest(url: URL(string: "https://oauth2.googleapis.com/token")!)
        req.httpMethod = "POST"
        req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        var bodyComps = URLComponents()
        bodyComps.queryItems = [
            URLQueryItem(name: "client_id", value: clientId),
            URLQueryItem(name: "code", value: code),
            URLQueryItem(name: "code_verifier", value: verifier),
            URLQueryItem(name: "grant_type", value: "authorization_code"),
            URLQueryItem(name: "redirect_uri", value: redirectURI),
        ]
        req.httpBody = bodyComps.percentEncodedQuery?.data(using: .utf8)

        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let errText = String(data: data, encoding: .utf8) ?? "Token exchange failed"
            throw NSError(domain: "LineJudgeAuth", code: 9, userInfo: [NSLocalizedDescriptionKey: errText])
        }
        let json = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        guard let idToken = json["id_token"] as? String, !idToken.isEmpty else {
            throw NSError(domain: "LineJudgeAuth", code: 10, userInfo: [NSLocalizedDescriptionKey: "Missing id_token"])
        }
        return GoogleAuthTokens(idToken: idToken, accessToken: json["access_token"] as? String)
    }

    nonisolated func presentationAnchor(for session: ASWebAuthenticationSession) -> ASPresentationAnchor {
        MainActor.assumeIsolated {
            let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
            if let keyWin = scenes.flatMap(\.windows).first(where: { $0.isKeyWindow }) {
                return keyWin
            }
            if let firstScene = scenes.first {
                return UIWindow(windowScene: firstScene)
            }
            return ASPresentationAnchor()
        }
    }

    private static func randomURLSafeString(byteCount: Int) -> String {
        var bytes = [UInt8](repeating: 0, count: byteCount)
        _ = SecRandomCopyBytes(kSecRandomDefault, byteCount, &bytes)
        return Data(bytes).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    private static func sha256Base64URL(_ input: String) -> String {
        let digest = SHA256.hash(data: Data(input.utf8))
        return Data(digest).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }
}
