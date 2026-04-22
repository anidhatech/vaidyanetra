/**
 * Authentication API calls.
 */

import apiClient from "./client";
import type { AuthUser, LoginCredentials, TokenResponse } from "@/types";

export async function loginUser(
  credentials: LoginCredentials
): Promise<TokenResponse> {
  const { data } = await apiClient.post<TokenResponse>(
    "/auth/login",
    credentials
  );
  return data;
}

export async function refreshToken(
  refresh_token: string
): Promise<TokenResponse> {
  const { data } = await apiClient.post<TokenResponse>("/auth/refresh", {
    refresh_token,
  });
  return data;
}

export async function fetchCurrentUser(): Promise<AuthUser> {
  const { data } = await apiClient.get<AuthUser>("/auth/me");
  return data;
}
