def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_l_model(nx_s, ny_s, nx_h, ny_h):
    xs = np.linspace(0.003, 0.148, nx_s)
    ys = np.linspace(-0.022, 0.022, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.152, 0.197, nx_h)
    yh = np.linspace(-0.022, 0.097, ny_h)
    hx, hy = np.meshgrid(xh, yh)
    head = np.column_stack((hx.ravel(), hy.ravel()))
    return np.vstack((shaft, head))


def make_l_boundary(step):
    segs = [
        ((0.0, -0.025), (0.2, -0.025)),
        ((0.2, -0.025), (0.2, 0.1)),
        ((0.2, 0.1), (0.15, 0.1)),
        ((0.15, 0.1), (0.15, 0.025)),
        ((0.15, 0.025), (0.0, 0.025)),
        ((0.0, 0.025), (0.0, -0.025)),
    ]
    parts = []
    for p0, p1 in segs:
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        n = max(2, int(math.ceil(length / step)) + 1)
        ts = np.linspace(0.0, 1.0, n)[:-1]
        parts.append(np.column_stack((p0[0] + dx * ts, p0[1] + dy * ts)))
    return np.vstack(parts)


def voxel_downsample_2d(xy, cell, max_pts=0):
    if len(xy) == 0:
        return xy
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    sx = np.bincount(inv, weights=xy[:, 0]) / cnt
    sy = np.bincount(inv, weights=xy[:, 1]) / cnt
    out = np.column_stack((sx, sy))
    if max_pts > 0 and len(out) > max_pts:
        idx = np.linspace(0, len(out) - 1, max_pts).astype(np.int64)
        out = out[idx]
    return out


def largest_component_2d(pts, cell):
    if len(pts) < 10:
        return pts
    min_x = float(np.min(pts[:, 0]))
    min_y = float(np.min(pts[:, 1]))
    ix = np.floor((pts[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    ux = uniq // stride
    uy = uniq - ux * stride
    key_to_u = {}
    for u_idx in range(len(uniq)):
        key_to_u[(int(ux[u_idx]), int(uy[u_idx]))] = u_idx
    visited = set()
    best_cells = []
    best_count = -1
    for u_idx in range(len(uniq)):
        uk = (int(ux[u_idx]), int(uy[u_idx]))
        if uk in visited:
            continue
        stack = [uk]
        visited.add(uk)
        comp_cells = []
        comp_count = 0
        while stack:
            cx, cy = stack.pop()
            ci = key_to_u[(cx, cy)]
            comp_cells.append(ci)
            comp_count += int(cnt[ci])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nk = (cx + dx, cy + dy)
                    if nk in key_to_u and nk not in visited:
                        visited.add(nk)
                        stack.append(nk)
        if comp_count > best_count:
            best_count = comp_count
            best_cells = comp_cells
    if best_count >= 10:
        mask = np.zeros(len(uniq), dtype=bool)
        mask[np.array(best_cells, dtype=np.int64)] = True
        return pts[mask[inv]]
    return pts


def estimate_top_z(z_vals):
    z_hi = float(np.percentile(z_vals, 99.5))
    z_lo = float(np.percentile(z_vals, 50))
    if z_hi - z_lo < 0.006 or len(z_vals) < 30:
        z_92 = float(np.percentile(z_vals, 92))
        band = z_vals[(z_vals >= z_92 - 0.012) & (z_vals <= z_92 + 0.010)]
        if len(band) >= 10:
            return float(np.median(band))
        return z_92
    bin_w = 0.004
    n_bins = max(4, int(math.ceil((z_hi - z_lo + 0.004) / bin_w)))
    hist, edges = np.histogram(z_vals, bins=n_bins, range=(z_lo, z_hi + 0.004))
    peak = int(np.max(hist))
    thresh = max(3, int(0.25 * peak))
    top_center = None
    for b in range(n_bins - 1, -1, -1):
        if int(hist[b]) >= thresh:
            top_center = 0.5 * (float(edges[b]) + float(edges[b + 1]))
            break
    if top_center is None:
        top_center = float(np.percentile(z_vals, 92))
    band = z_vals[np.abs(z_vals - top_center) <= 0.008]
    if len(band) >= 10:
        return float(np.median(band))
    return top_center


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def origin_from_centroid(cx, cy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = cx - (c * 0.1204545 - s * 0.0170455)
    ty = cy - (s * 0.1204545 + c * 0.0170455)
    return tx, ty


def centroid_from_origin(tx, ty, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    cx = tx + (c * 0.1204545 - s * 0.0170455)
    cy = ty + (s * 0.1204545 + c * 0.0170455)
    return cx, cy


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, edge_xy, cap_dist):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap_sq = cap_dist * cap_dist
    d_out = np.sqrt(np.minimum(dist_to_l_sq(lx, ly), cap_sq))
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p = np.sqrt(np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq))
    if edge_xy is None:
        return float(1.15 * np.mean(d_out) + 0.85 * np.mean(d_m2p))
    ex = edge_xy[:, 0:1] - lx[np.newaxis, :]
    ey = edge_xy[:, 1:2] - ly[np.newaxis, :]
    d_e2p = np.sqrt(np.minimum(np.min(ex * ex + ey * ey, axis=1), cap_sq))
    return float(1.20 * np.mean(d_out) + 0.50 * np.mean(d_m2p) + 0.50 * np.mean(d_e2p))


def refine_centroid_pose(cx, cy, yaw, xy_ds, model_xy, edge_xy, cap_dist, step_xy, step_yaw, rounds):
    tx, ty = origin_from_centroid(cx, cy, yaw)
    best_sc = score_l_pose(tx, ty, yaw, xy_ds, model_xy, edge_xy, cap_dist)
    best_cx = cx
    best_cy = cy
    best_yaw = yaw
    for round_idx in range(rounds):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            cur_yaw = best_yaw
            for dyaw in (-step_yaw, step_yaw):
                cand_yaw = norm_angle(cur_yaw + dyaw)
                ctx_x, ctx_y = origin_from_centroid(best_cx, best_cy, cand_yaw)
                sc = score_l_pose(ctx_x, ctx_y, cand_yaw, xy_ds, model_xy, edge_xy, cap_dist)
                if sc < best_sc:
                    best_sc = sc
                    best_yaw = cand_yaw
                    improved = True
            cur_cx = best_cx
            cur_cy = best_cy
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    if dx == 0.0 and dy == 0.0:
                        continue
                    cand_cx = cur_cx + dx
                    cand_cy = cur_cy + dy
                    ctx_x, ctx_y = origin_from_centroid(cand_cx, cand_cy, best_yaw)
                    sc = score_l_pose(ctx_x, ctx_y, best_yaw, xy_ds, model_xy, edge_xy, cap_dist)
                    if sc < best_sc:
                        best_sc = sc
                        best_cx = cand_cx
                        best_cy = cand_cy
                        improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_sc, best_cx, best_cy, norm_angle(best_yaw)


def collect_seeds(angle_results, min_sep, max_count):
    angle_results.sort(key=lambda item: item[0])
    seeds = []
    for item in angle_results:
        yw = item[3]
        far = True
        for prev in seeds:
            if abs(norm_angle(yw - prev[3])) < min_sep:
                far = False
                break
        if far:
            seeds.append(item)
            if len(seeds) >= max_count:
                break
    return seeds


def eval_yaw_grid(yaw_list, xy_coarse, model_coarse, edge_coarse, cx_mean, cy_mean):
    results = []
    for yaw in yaw_list:
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.1204545, -s * cx_mean + c * cy_mean - 0.0170455),
            (x_hi - 0.2, y_hi - 0.1),
            (x_hi - 0.2, y_lo + 0.025),
            (x_lo, y_lo + 0.025),
            (x_lo, y_hi - 0.1),
        ]
        best_a_sc = 1e9
        best_a_tx = cx_mean
        best_a_ty = cy_mean
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, edge_coarse, 0.05)
            if sc < best_a_sc:
                best_a_sc = sc
                best_a_tx = tx
                best_a_ty = ty
        cand_cx, cand_cy = centroid_from_origin(best_a_tx, best_a_ty, yw)
        results.append((best_a_sc, cand_cx, cand_cy, yw))
    return results


def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.5]
    if len(pts) < 10:
        return None
    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.12]
    if len(pts) < 10:
        return None
    comp = largest_component_2d(pts, 0.025)
    if len(comp) < 20 and len(pts) >= 20:
        comp = largest_component_2d(pts, 0.04)
    if len(comp) >= 10:
        pts = comp

    z_top_ref = estimate_top_z(pts[:, 2])
    tool_z = z_top_ref - 0.025

    use_pts = pts[(pts[:, 2] >= z_top_ref - 0.043) & (pts[:, 2] <= z_top_ref + 0.015)]
    if len(use_pts) < 15:
        use_pts = pts
    use_comp = largest_component_2d(use_pts, 0.025)
    if len(use_comp) >= 15:
        use_pts = use_comp
    xy = use_pts[:, :2]

    xy_coarse = voxel_downsample_2d(xy, 0.012, 180)
    xy_fine = voxel_downsample_2d(xy, 0.006, 450)
    xy_polish = voxel_downsample_2d(xy, 0.0035, 900)
    if len(xy_coarse) < 15:
        xy_coarse = xy
    if len(xy_fine) < 20:
        xy_fine = xy
    if len(xy_polish) < 25:
        xy_polish = xy_fine

    model_coarse = make_l_model(10, 4, 4, 8)
    edge_coarse = make_l_boundary(0.025)
    model_fine = make_l_model(16, 5, 5, 13)
    edge_fine = make_l_boundary(0.012)
    model_polish = make_l_model(20, 6, 6, 16)
    edge_polish = make_l_boundary(0.007)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))

    yaw_limit = math.radians(75.0)
    in_grid = np.linspace(-yaw_limit, yaw_limit, 61)
    out_left = np.linspace(-math.pi, -yaw_limit, 22)[:-1]
    out_right = np.linspace(yaw_limit, math.pi, 22)[1:-1]
    out_grid = np.concatenate((out_left, out_right))

    in_results = eval_yaw_grid(in_grid, xy_coarse, model_coarse, edge_coarse, cx_mean, cy_mean)
    out_results = eval_yaw_grid(out_grid, xy_coarse, model_coarse, edge_coarse, cx_mean, cy_mean)

    in_seeds = collect_seeds(in_results, 0.22, 6)
    out_seeds = collect_seeds(out_results, 0.28, 3)

    fine_in = []
    for sc0, cx0, cy0, yw0 in in_seeds:
        res = refine_centroid_pose(cx0, cy0, yw0, xy_fine, model_fine, edge_fine, 0.03, 0.008, 0.045, 4)
        fine_in.append(res)
    fine_in.sort(key=lambda item: item[0])

    fine_out = []
    for sc0, cx0, cy0, yw0 in out_seeds:
        res = refine_centroid_pose(cx0, cy0, yw0, xy_fine, model_fine, edge_fine, 0.03, 0.008, 0.055, 4)
        fine_out.append(res)
    fine_out.sort(key=lambda item: item[0])

    best_in = None
    for idx in range(min(2, len(fine_in))):
        sc0, cx0, cy0, yw0 = fine_in[idx]
        res = refine_centroid_pose(cx0, cy0, yw0, xy_polish, model_polish, edge_polish, 0.015, 0.003, 0.025, 5)
        if best_in is None or res[0] < best_in[0]:
            best_in = res

    best_out = None
    if len(fine_out) > 0:
        sc0, cx0, cy0, yw0 = fine_out[0]
        best_out = refine_centroid_pose(cx0, cy0, yw0, xy_polish, model_polish, edge_polish, 0.015, 0.003, 0.025, 5)

    chosen = best_in
    if chosen is None:
        chosen = best_out
    elif best_out is not None and best_out[0] < 0.65 * chosen[0]:
        chosen = best_out

    if chosen is None:
        return None
    best_sc, best_cx, best_cy, best_yaw = chosen
    best_tx, best_ty = origin_from_centroid(best_cx, best_cy, best_yaw)
    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])

    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 10:
            fit = fit_tool_pose(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit

    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_angle(float(red_res[1]))
            ox, oy = origin_from_centroid(float(r_xyz[0]), float(r_xyz[1]), r_yaw)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw) if tool_yaw is not None else 0.0
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.04


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0]) + c * gx_local
    gy = float(tool_xyz[1]) + s * gx_local
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12

    robot.open()
    grip_offset = 0.0
    grip_yaw = tool_yaw
    if not robot.move([gx, gy, z_hover], grip_yaw):
        grip_offset = math.pi
        grip_yaw = norm_angle(tool_yaw + math.pi)
        robot.move([gx, gy, z_hover], grip_yaw)

    z_grasp_used = z_grasp
    if not robot.move([gx, gy, z_grasp], grip_yaw):
        if robot.move([gx, gy, z_grasp + 0.005], grip_yaw):
            z_grasp_used = z_grasp + 0.005
    robot.close()
    robot.move([gx, gy, z_hover], grip_yaw)

    ctx['z_grasp'] = z_grasp_used
    ctx['grip_yaw_offset'] = grip_offset
    ctx['grasp_x_local'] = gx_local


def cube_half_extent(cube_yaw, phi):
    theta = norm_angle(cube_yaw - phi)
    return 0.02 * (abs(math.cos(theta)) + abs(math.sin(theta)))


def build_hook_candidates(phi_radial, cube_yaw):
    candidates = []
    # Tier 1: generous hook-face clearance and small mostly-positive delta
    for lx_c in (0.106, 0.113):
        for delta in (0.06, 0.0, 0.15, 0.25, -0.06):
            phi = norm_angle(phi_radial + delta)
            if lx_c + cube_half_extent(cube_yaw, phi) <= 0.146:
                candidates.append((lx_c, 0.0625, phi))
    # Tier 2: expanded reach (negative delta increases TCP radial reach significantly)
    for delta in (-0.18, -0.32, -0.46, -0.60, -0.74, 0.36, 0.50):
        phi = norm_angle(phi_radial + delta)
        h_ext = cube_half_extent(cube_yaw, phi)
        for lx_c in (0.110, 0.118, 0.124):
            if lx_c + h_ext <= 0.146:
                candidates.append((lx_c, 0.0625, phi))
    # Tier 3: extreme reach fallback with slightly wider pocket offsets
    for delta in (-0.88, -1.02, 0.65, 0.80):
        phi = norm_angle(phi_radial + delta)
        h_ext = cube_half_extent(cube_yaw, phi)
        for lx_c in (0.116, 0.124):
            if lx_c + h_ext <= 0.149:
                for ly_c in (0.0625, 0.058, 0.067):
                    candidates.append((lx_c, ly_c, phi))
    return candidates


def try_hook_once(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = z_grasp + 0.008
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075, z_grasp + 0.058]
    hook_z_levels = [z_hook, z_hook + 0.006, z_hook + 0.012]

    candidates = build_hook_candidates(phi_radial, cube_yaw)
    for lx_c, ly_c, phi in candidates:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        yaw_cmd = norm_angle(phi + grip_offset)
        c = math.cos(phi)
        s = math.sin(phi)
        tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
        tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
        reached_hover = None
        for z_hover in hover_levels:
            if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                reached_hover = z_hover
                break
        if reached_hover is not None:
            for zh_try in hook_z_levels:
                if robot.move([tcp_x, tcp_y, zh_try], yaw_cmd):
                    ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                    ctx['hook_phi'] = phi
                    ctx['hook_yaw_cmd'] = yaw_cmd
                    ctx['hook_z'] = zh_try
                    ctx['hook_hover_z'] = reached_hover
                    ctx['hook_lx_c'] = lx_c
                    return True
    return False


def execute_hook(robot, ctx):
    if not try_hook_once(robot, ctx):
        return False
    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.array(check[0], dtype=float)
        old_cube = np.asarray(ctx['cube_xyz'][:2], dtype=float)
        shift = float(np.linalg.norm(new_cube[:2] - old_cube))
        if shift > 0.025:
            tcp_xy = np.asarray(ctx['hook_tcp_xy'], dtype=float)
            phi = float(ctx['hook_phi'])
            gx_local = float(ctx.get('grasp_x_local', 0.04))
            c = math.cos(phi)
            s = math.sin(phi)
            dx = float(new_cube[0] - tcp_xy[0])
            dy = float(new_cube[1] - tcp_xy[1])
            lx = c * dx + s * dy + gx_local
            ly = -s * dx + c * dy
            outside = (lx < 0.045) or (lx > 0.155) or (ly < 0.015) or (ly > 0.110)
            if outside:
                z_hover = float(ctx.get('hook_hover_z', float(ctx.get('z_grasp', 0.027)) + 0.10))
                yaw_cmd = float(ctx['hook_yaw_cmd'])
                robot.move([float(tcp_xy[0]), float(tcp_xy[1]), z_hover], yaw_cmd)
                ctx['cube_xyz'] = new_cube
                ctx['cube_yaw'] = float(check[1])
                return try_hook_once(robot, ctx)
    return True


def hook(robot, ctx):
    execute_hook(robot, ctx)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.110))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    if u_loc_y >= 0.0:
        u_pull = u_radial
    else:
        u_pull = np.array([-c, -s], dtype=float)

    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.44
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.55)

    n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
    last_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.28:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            break

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.09], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) >= 0.56:
            ctx['cube_xyz'] = new_cube
            ctx['cube_yaw'] = float(check[1])
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)