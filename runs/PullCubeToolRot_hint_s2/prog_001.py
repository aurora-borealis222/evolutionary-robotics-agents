def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_l_model(nx_s, ny_s, nx_h, ny_h):
    xs = np.linspace(0.004, 0.146, nx_s)
    ys = np.linspace(-0.021, 0.021, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.154, 0.196, nx_h)
    yh = np.linspace(-0.021, 0.096, ny_h)
    hx, hy = np.meshgrid(xh, yh)
    head = np.column_stack((hx.ravel(), hy.ravel()))
    return np.vstack((shaft, head))


def voxel_downsample_2d(xy, cell):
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
    return np.column_stack((sx, sy))


def largest_xy_cluster(pts, cell):
    if len(pts) < 20:
        return pts
    xy = pts[:, :2]
    med_xy = np.median(xy, axis=0)
    keep = np.linalg.norm(xy - med_xy, axis=1) < 0.5
    if int(np.sum(keep)) >= 10:
        pts = pts[keep]
        xy = pts[:, :2]
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    cell_counts = {}
    for idx_u in range(len(uniq)):
        k = int(uniq[idx_u])
        cx = k // stride
        cy = k - cx * stride
        cell_counts[(cx, cy)] = int(cnt[idx_u])
    visited = set()
    best_comp = None
    best_total = -1
    for start in cell_counts:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        comp = []
        total = 0
        while stack:
            cx, cy = stack.pop()
            comp.append((cx, cy))
            total += cell_counts[(cx, cy)]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in cell_counts and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if total > best_total:
            best_total = total
            best_comp = comp
    if best_comp is None:
        return pts
    best_keys = set()
    for cx, cy in best_comp:
        best_keys.add(cx * stride + cy)
    keep_u = np.array([int(u) in best_keys for u in uniq], dtype=bool)
    return pts[keep_u[inv]]


def build_dist_grid(xy_ds, cell, max_dist):
    pad = max_dist + 0.01
    gx0 = float(np.min(xy_ds[:, 0])) - pad
    gy0 = float(np.min(xy_ds[:, 1])) - pad
    span_x = float(np.max(xy_ds[:, 0])) + pad - gx0
    span_y = float(np.max(xy_ds[:, 1])) + pad - gy0
    nx = min(140, int(math.ceil(span_x / cell)) + 1)
    ny = min(140, int(math.ceil(span_y / cell)) + 1)
    cell_x = span_x / max(1, nx - 1)
    cell_y = span_y / max(1, ny - 1)
    eff_cell = max(cell_x, cell_y)
    ix = np.clip(np.round((xy_ds[:, 0] - gx0) / eff_cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.round((xy_ds[:, 1] - gy0) / eff_cell).astype(np.int64), 0, ny - 1)
    occ = np.zeros((nx, ny), dtype=bool)
    occ[ix, iy] = True
    dist = np.where(occ, 0.0, max_dist)
    diag = eff_cell * 1.41421356
    n_iter = min(16, int(math.ceil(max_dist / eff_cell)) + 1)
    for it in range(n_iter):
        d_pad = np.pad(dist, 1, mode='constant', constant_values=max_dist)
        d_orth = np.minimum(
            np.minimum(d_pad[:-2, 1:-1], d_pad[2:, 1:-1]),
            np.minimum(d_pad[1:-1, :-2], d_pad[1:-1, 2:])
        ) + eff_cell
        d_diag = np.minimum(
            np.minimum(d_pad[:-2, :-2], d_pad[:-2, 2:]),
            np.minimum(d_pad[2:, :-2], d_pad[2:, 2:])
        ) + diag
        dist = np.minimum(dist, np.minimum(d_orth, d_diag))
    return dist, gx0, gy0, eff_cell, nx, ny, max_dist


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def score_l_grid(tx, ty, yaw, xy_ds, model_xy, grid_info, cap_sq):
    dist, gx0, gy0, eff_cell, nx, ny, max_dist = grid_info
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)

    wx = tx + c * model_xy[:, 0] - s * model_xy[:, 1]
    wy = ty + s * model_xy[:, 0] + c * model_xy[:, 1]
    qx = np.round((wx - gx0) / eff_cell).astype(np.int64)
    qy = np.round((wy - gy0) / eff_cell).astype(np.int64)
    inb = (qx >= 0) & (qx < nx) & (qy >= 0) & (qy < ny)
    dm = np.full(len(wx), max_dist, dtype=float)
    if np.any(inb):
        dm[inb] = dist[qx[inb], qy[inb]]
    d_m2p_sq = np.minimum(dm * dm, cap_sq)
    return float(0.6 * np.mean(d_out_sq) + 0.4 * np.mean(d_m2p_sq))


def score_l_exact(tx, ty, yaw, xy_ds, model_xy, cap_sq):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
    return float(0.6 * np.mean(d_out_sq) + 0.4 * np.mean(d_m2p_sq))


def refine_l_pose(tx, ty, yaw, xy_fine, model_fine, cap_sq):
    best_tx = float(tx)
    best_ty = float(ty)
    best_yaw = float(yaw)
    best_score = score_l_exact(best_tx, best_ty, best_yaw, xy_fine, model_fine, cap_sq)
    step_xy = 0.008
    step_yaw = 0.045
    dirs = [
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (1, 1, 0), (-1, -1, 0),
        (1, -1, 0), (-1, 1, 0),
    ]
    for round_idx in range(6):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            for dx, dy, dyaw in dirs:
                ntx = cur_tx + dx * step_xy
                nty = cur_ty + dy * step_xy
                nyaw = cur_yaw + dyaw * step_yaw
                sc = score_l_exact(ntx, nty, nyaw, xy_fine, model_fine, cap_sq)
                if sc < best_score:
                    best_score = sc
                    best_tx = ntx
                    best_ty = nty
                    best_yaw = nyaw
                    improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_tx, best_ty, norm_angle(best_yaw), best_score


def estimate_tool_z(pts):
    zs = pts[:, 2]
    med_z = float(np.median(zs))
    keep_z = np.abs(zs - med_z) < 0.08
    if int(np.sum(keep_z)) >= 10:
        pts = pts[keep_z]
        zs = pts[:, 2]
    z_min = float(np.min(zs))
    z_max = float(np.max(zs))
    if z_max - z_min < 0.015:
        top_pts = pts
    else:
        n_bins = max(5, min(60, int(math.ceil((z_max - z_min) / 0.004))))
        hist, edges = np.histogram(zs, bins=n_bins, range=(z_min, z_max))
        if len(hist) >= 3:
            shist = hist[:-2] + hist[1:-1] + hist[2:]
            centers = 0.5 * (edges[1:-2] + edges[2:-1])
        else:
            shist = hist
            centers = 0.5 * (edges[:-1] + edges[1:])
        max_h = float(np.max(shist))
        good = np.where(shist >= 0.35 * max_h)[0]
        if len(good) > 0:
            z_peak = float(centers[int(good[-1])])
        else:
            z_peak = float(np.percentile(zs, 90))
        top_pts = pts[np.abs(zs - z_peak) <= 0.010]
        if len(top_pts) < 20:
            top_pts = pts[np.abs(zs - z_peak) <= 0.016]
        if len(top_pts) < 15:
            top_pts = pts[zs >= float(np.percentile(zs, 70))]
    tool_z = float(np.median(top_pts[:, 2]) - 0.025)
    return top_pts, tool_z


def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    pts = largest_xy_cluster(pts, 0.03)
    if len(pts) < 10:
        return None
    top_pts, tool_z = estimate_tool_z(pts)
    if len(top_pts) < 10:
        top_pts = pts
    xy = top_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.007)
    if len(xy_coarse) < 6:
        return None
    model_coarse = make_l_model(11, 4, 4, 9)
    model_fine = make_l_model(14, 5, 5, 11)
    grid_info = build_dist_grid(xy_coarse, 0.004, 0.045)
    coarse_cap_sq = 0.035 * 0.035
    fine_cap_sq = 0.025 * 0.025

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))

    yaws_in = np.linspace(-1.31, 1.31, 53)
    yaws_out_pos = np.linspace(1.38, math.pi, 26)
    yaws_out_neg = np.linspace(-math.pi, -1.38, 26)
    all_yaws = np.concatenate((yaws_in, yaws_out_pos, yaws_out_neg))

    candidates = []
    for yaw in all_yaws:
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        rx_c = c * cx_mean + s * cy_mean
        ry_c = -s * cx_mean + c * cy_mean
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (rx_c - 0.12045, ry_c - 0.01705),
            (x_hi - 0.2, y_hi - 0.1),
            (x_lo, y_lo + 0.025),
            (x_lo, y_hi - 0.1),
            (x_hi - 0.2, y_lo + 0.025),
        ]
        best_y_sc = 1e9
        best_y_tx = 0.0
        best_y_ty = 0.0
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_grid(tx, ty, yw, xy_coarse, model_coarse, grid_info, coarse_cap_sq)
            if sc < best_y_sc:
                best_y_sc = sc
                best_y_tx = tx
                best_y_ty = ty
        candidates.append((best_y_sc, best_y_tx, best_y_ty, norm_angle(yw)))

    candidates.sort(key=lambda item: item[0])
    chosen = []
    for item in candidates:
        sc, tx, ty, yw = item
        if len(chosen) >= 3:
            break
        distinct = True
        for c_item in chosen:
            if abs(norm_angle(yw - c_item[3])) < 0.15:
                distinct = False
                break
        if distinct:
            chosen.append(item)

    in_range_added = 0
    for item in candidates:
        sc, tx, ty, yw = item
        if abs(yw) <= 1.35:
            distinct = True
            for c_item in chosen:
                if abs(norm_angle(yw - c_item[3])) < 0.12:
                    distinct = False
                    break
            if distinct:
                chosen.append(item)
                in_range_added += 1
                if in_range_added >= 2:
                    break

    best_in_score = 1e9
    best_in_pose = None
    best_all_score = 1e9
    best_all_pose = None

    for item in chosen:
        sc0, tx0, ty0, yw0 = item
        rtx, rty, ryw, rsc = refine_l_pose(tx0, ty0, yw0, xy_fine, model_fine, fine_cap_sq)
        if rsc < best_all_score:
            best_all_score = rsc
            best_all_pose = (rtx, rty, ryw)
        if abs(ryw) <= 1.35 and rsc < best_in_score:
            best_in_score = rsc
            best_in_pose = (rtx, rty, ryw)

    if best_in_pose is not None and (best_all_pose is None or best_all_score >= 0.7 * best_in_score):
        final_tx, final_ty, final_yaw = best_in_pose
    else:
        final_tx, final_ty, final_yaw = best_all_pose

    return np.array([final_tx, final_ty, tool_z], dtype=float), norm_angle(final_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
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
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
            oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw

    ctx['tool_xyz'] = np.asarray(tool_xyz, dtype=float)
    ctx['tool_yaw'] = float(tool_yaw)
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

    if not robot.move([gx, gy, z_grasp], grip_yaw):
        robot.move([gx, gy, z_grasp + 0.005], grip_yaw)
    robot.close()
    robot.move([gx, gy, z_hover], grip_yaw)

    ctx['z_grasp'] = z_grasp
    ctx['grip_yaw_offset'] = grip_offset
    ctx['grasp_x_local'] = gx_local


def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = z_grasp + 0.008
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075]
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15]
    pocket_candidates = [
        (0.112, 0.0625),
        (0.116, 0.0625),
        (0.120, 0.0625),
        (0.124, 0.0625),
        (0.112, 0.058),
    ]

    for lx_c, ly_c in pocket_candidates:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        for delta in delta_candidates:
            phi = norm_angle(phi_radial + delta)
            yaw_cmd = norm_angle(phi + grip_offset)
            c = math.cos(phi)
            s = math.sin(phi)
            tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
            tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
            for z_hover in hover_levels:
                if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                    if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                        ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                        ctx['hook_phi'] = phi
                        ctx['hook_yaw_cmd'] = yaw_cmd
                        ctx['hook_z'] = z_hook
                        ctx['hook_lx_c'] = lx_c
                        return True
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.112))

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
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)