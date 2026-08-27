import numpy as np


B_PZ90 = 6356751.3618
E2_PZ90 = 0.0066943662
A_PZ90 = B_PZ90 / np.sqrt(1.0 - E2_PZ90)
BOWRING_MAX_ITER = 10
BOWRING_TOLERANCE = 1e-12
GIMBAL_LOCK_THRESHOLD = 0.9999995


def _radius_of_curvature_prime_vertical(sin_lat: float) -> float:
    return A_PZ90 / np.sqrt(1.0 - E2_PZ90 * sin_lat ** 2)


def _DCM_e_to_n(lat: float, lon: float) -> np.ndarray:
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    C_e_n = np.array([
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [-sin_lon,          cos_lon,         0.0],
        [-cos_lat * cos_lon, -cos_lat * sin_lon, -sin_lat],
    ])
    return C_e_n


def orthonormalize(C: np.ndarray) -> np.ndarray:
    return C @ (1.5 * np.eye(3) - 0.5 * C.T @ C)


def LLF_to_ECEF(lat: float, lon: float, alt: float, V_N: float, V_E: float, V_H: float) -> tuple:
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    N_curv = _radius_of_curvature_prime_vertical(sin_lat)
    X = (N_curv + alt) * cos_lat * cos_lon
    Y = (N_curv + alt) * cos_lat * sin_lon
    Z = (N_curv * (1.0 - E2_PZ90) + alt) * sin_lat

    r_e = np.array([X, Y, Z])
    C_e_n = _DCM_e_to_n(lat, lon)
    v_n = np.array([V_N, V_E, -V_H])
    v_e = C_e_n.T @ v_n

    return r_e, v_e


def ECEF_to_LLF(X, Y, Z, V_X, V_Y, V_Z) -> tuple:

    r_xy = np.sqrt(X ** 2 + Y ** 2)
    if r_xy < 1e-9 and abs(Z) < 1e-9:
        raise ValueError
    lon = np.arctan2(Y, X)

    lat_prev = np.arctan2(Z, r_xy * (1.0 - E2_PZ90))

    lat = lat_prev
    alt = 0.0
    for _ in range(BOWRING_MAX_ITER):
        sin_lat = np.sin(lat_prev)
        N_curv = _radius_of_curvature_prime_vertical(sin_lat)

        cos_lat_prev = np.cos(lat_prev)
        if abs(cos_lat_prev) < 1e-12:
            alt = abs(Z) - N_curv * (1.0 - E2_PZ90)
            lat = np.sign(Z) * (np.pi / 2.0)
            break

        alt_iter = r_xy / cos_lat_prev - N_curv
        lat_new = np.arctan2(Z, r_xy * (1.0 - E2_PZ90 * N_curv / (N_curv + alt_iter)))

        if abs(lat_new - lat_prev) < BOWRING_TOLERANCE:
            lat = lat_new
            alt = alt_iter
            break

        lat_prev = lat_new
        lat = lat_new
        alt = alt_iter

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    N_curv = _radius_of_curvature_prime_vertical(sin_lat)
    if abs(cos_lat) > 1e-12:
        alt = r_xy / cos_lat - N_curv
    C_e_n = _DCM_e_to_n(lat, lon)
    V_temp = C_e_n @ np.array([V_X, V_Y, V_Z])
    V_N, V_E, V_H = V_temp

    return lat, lon, alt, V_N, V_E, -V_H


def Euler_to_DCM_ecef(psi: float, theta: float, gamma: float,
                      lat: float, lon: float) -> np.ndarray:
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    c_theta, s_theta = np.cos(theta), np.sin(theta)
    c_gamma, s_gamma = np.cos(gamma), np.sin(gamma)

    C_b_n = np.array([
        [c_theta * c_psi,
         c_theta * s_psi,
         -s_theta],

        [s_gamma * s_theta * c_psi - c_gamma * s_psi,
         s_gamma * s_theta * s_psi + c_gamma * c_psi,
         s_gamma * c_theta],

        [c_gamma * s_theta * c_psi + s_gamma * s_psi,
         c_gamma * s_theta * s_psi - s_gamma * c_psi,
         c_gamma * c_theta],
    ])

    C_e_n = _DCM_e_to_n(lat, lon)
    C_b_e = C_e_n.T @ C_b_n

    return orthonormalize(C_b_e)


def DCM_ECEF_to_Euler(C_b_e: np.ndarray, lat: float, lon: float) -> tuple:
    C_e_n = _DCM_e_to_n(lat, lon)
    C_b_n = C_e_n @ C_b_e

    c13 = C_b_n[0, 2]

    if abs(c13) < GIMBAL_LOCK_THRESHOLD:
        theta = -np.arcsin(np.clip(c13, -1.0, 1.0))
        psi = np.arctan2(C_b_n[0, 1], C_b_n[0, 0])
        gamma = np.arctan2(C_b_n[1, 2], C_b_n[2, 2])
    else:
        if c13 <= -1.0 + 1e-9:
            theta = np.pi / 2.0
            psi = -np.arctan2(C_b_n[1, 0], C_b_n[2, 0])
        else:
            theta = -np.pi / 2.0
            psi = np.arctan2(-C_b_n[1, 0], -C_b_n[2, 0])
        gamma = 0.0

    return psi, theta, gamma


if __name__ == "__main__":
    B0 = np.radians(55.75)
    lam0 = np.radians(37.62)
    h0 = 150.0
    vN0, vE0, vD0 = 12.5, -3.2, -0.8

    r_e, v_e = LLF_to_ECEF(B0, lam0, h0, vN0, vE0, vD0)
    B1, lam1, h1, vN1, vE1, vD1 = ECEF_to_LLF(
        r_e[0], r_e[1], r_e[2],
        v_e[0], v_e[1], v_e[2])

    print(f"  B:    {np.degrees(B0):.10f} -> {np.degrees(B1):.10f} град")
    print(f"  lam:  {np.degrees(lam0):.10f} -> {np.degrees(lam1):.10f} град")
    print(f"  h:    {h0:.6f} -> {h1:.6f} м")
    print(f"  vN:   {vN0:.6f} -> {vN1:.6f} м/с")
    print(f"  vE:   {vE0:.6f} -> {vE1:.6f} м/с")
    print(f"  vD:   {vD0:.6f} -> {vD1:.6f} м/с")

    print("\n=== Тест 3-4: Euler -> DCM -> Euler ===")
    psi0 = np.radians(45.0)
    theta0 = np.radians(10.0)
    gamma0 = np.radians(-5.0)

    C_b_e = Euler_to_DCM_ecef(psi0, theta0, gamma0, B0, lam0)
    psi1, theta1, gamma1 = DCM_ECEF_to_Euler(C_b_e, B0, lam0)

    print(f"  psi:   {np.degrees(psi0):.10f} -> {np.degrees(psi1):.10f} град")
    print(f"  theta: {np.degrees(theta0):.10f} -> {np.degrees(theta1):.10f} град")
    print(f"  gamma: {np.degrees(gamma0):.10f} -> {np.degrees(gamma1):.10f} град")

    print(f"\n  det(C_b_e) = {np.linalg.det(C_b_e):.12f} (ожидается 1.0)")
    ortho_err = np.max(np.abs(C_b_e @ C_b_e.T - np.eye(3)))
    print(f"  max|C*C^T - I| = {ortho_err:.2e} (ожидается ~0)")

    print("\n=== Тест на особую точку (theta = 90 град) ===")
    psi0 = np.radians(30.0)
    theta0 = np.radians(89.9999)
    gamma0 = np.radians(0.0)

    C_b_e_pole = Euler_to_DCM_ecef(psi0, theta0, gamma0, B0, lam0)
    psi1, theta1, gamma1 = DCM_ECEF_to_Euler(C_b_e_pole, B0, lam0)
    print(f"  psi:   {np.degrees(psi0):.4f} -> {np.degrees(psi1):.4f} град")
    print(f"  theta: {np.degrees(theta0):.4f} -> {np.degrees(theta1):.4f} град")
    print(f"  gamma: {np.degrees(gamma0):.4f} -> {np.degrees(gamma1):.4f} град "
          f"(ожидается ~0 по построению обработки вырождения)")
