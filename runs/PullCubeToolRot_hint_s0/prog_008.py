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


def filter_largest_cluster_2d(pts, cell):
    if len(pts) < 10:
        return pts
    min_x = float(np.min(pts[:, 0]))
    min_y = float(np.min(pts[:, 1]))
    ix = np.floor((pts[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    cell_map = {}
    for idx in range(len(uniq)):
        k = int(uniq[idx])
        cx = k // stride
        cy = k % stride
        cell_map[(cx, cy)] = (idx, int(cnt[idx]))
    visited = set()
    best_cells = set()
    best_total = -1
    for start in cell_map:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        comp = set()
        total = 0
        while stack:
            cx, cy = stack.pop()
            c_idx, c_cnt = cell_map[(cx, cy)]
            comp.add(c_idx)
            total += c_cnt
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in cell_map and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if total > best_total:
            best_total = total
            best_cells = comp
    if best_total < 6:
        return pts
    keep = np.zeros(len(uniq), dtype=bool)
    for c_idx in best_cells:
        keep[c_idx] = True
    return pts[keep[inv]]


def pca_angles_2d(xy):
    if len(xy) < 5:
        return []
    centered = xy - np.mean(xy, axis=0)
    cov = np.dot(centered.T, centered) / float(len(xy))
    eigvals, eigvecs = np.linalg.eigh(cov)
    v_major = eigvecs[:, 1]
    base_ang = math.atan2(float(v_major[1]), float(v_major[0]))
    return [
        norm_angle(base_ang),
        norm_angle(base_ang + math.pi),
        norm_angle(base_ang + 0.5 * math.pi),
        norm_angle(base_ang - 0.5 * math.pi),
    ]


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap, out_weight):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(out_weight * np.mean(d_out_sq) + np.mean(d_m2p_sq))


def refine_l_pose(init_tx, init_ty, init_yaw, xy_ds, model_xy):
    best_tx = init_tx
    best_ty = init_ty
    best_yaw = init_yaw
    out_weight = 1.35
    step_xy = 0.010
    step_yaw = 0.06
    for round_idx in range(8):
        cap = (0.025 * 0.025) if round_idx < 4 else (0.015 * 0.015)
        best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap, out_weight)
        improved = True
        tries = 0
        while improved and tries < 5:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            c = math.cos(cur_yaw)
            s = math.sin(cur_yaw)
            piv_x = cur_tx + c * 0.12045 - s * 0.01705
            piv_y = cur_ty + s * 0.12045 + c * 0.01705
            for dyaw in (-step_yaw, step_yaw):
                cd = math.cos(dyaw)
                sd = math.sin(dyaw)
                rx = cur_tx - piv_x
                ry = cur_ty - piv_y
                ntx = piv_x + cd * rx - sd * ry
                nty = piv_y + sd * rx + cd * ry
                nyaw = norm_angle(cur_yaw + dyaw)
                sc = score_l_pose(ntx, nty, nyaw, xy_ds, model_xy, cap, out_weight)
                if sc < best_score:
                    best_score = sc
                    best_tx = ntx
                    best_ty = nty
                    best_yaw = nyaw
                    improved = True
            base_tx = best_tx
            base_ty = best_ty
            base_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    if dx == 0.0 and dy == 0.0:
                        continue
                    sc = score_l_pose(base_tx + dx, base_ty + dy, base_yaw, xy_ds, model_xy, cap, out_weight)
                    if sc < best_score:
                        best_score = sc
                        best_tx = base_tx + dx
                        best_ty = base_ty + dy
                        improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    final_score = score_l_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, 0.015 * 0.015, out_weight)
    return best_tx, best_ty, norm_angle(best_yaw), final_score


def fit_tool_pose(pts, hint_yaw):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 6:
        return None
    pts = filter_largest_cluster_2d(pts, 0.035)
    if len(pts) < 6:
        return None
    med_z = float(np.median(pts[:, 2]))
    z_band = pts[np.abs(pts[:, 2] - med_z) < 0.06]
    if len(z_band) >= 6:
        pts = z_band
    z_hi = float(np.percentile(pts[:, 2], 96))
    top_pts = pts[pts[:, 2] >= z_hi - 0.015]
    if len(top_pts) >= 20:
        use_pts = top_pts
        z_top_tight = top_pts[top_pts[:, 2] >= z_hi - 0.006]
        if len(z_top_tight) >= 10:
            tool_z = float(np.median(z_top_tight[:, 2]) - 0.025)
        else:
            tool_z = float(np.median(top_pts[:, 2]) - 0.025)
    else:
        use_pts = pts
        tool_z = float(z_hi - 0.025)

    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.010)
    xy_fine = voxel_downsample_2d(xy, 0.006)
    if len(xy_coarse) < 4:
        xy_coarse = xy
    if len(xy_fine) < 4:
        xy_fine = xy
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(19, 6, 6, 16)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    cap_c = 0.04 * 0.04
    w_out_c = 1.25

    angle_sweep = [float(a) for a in np.linspace(-math.pi, math.pi, 72, endpoint=False)]
    extra_angles = pca_angles_2d(xy_coarse)
    if hint_yaw is not None:
        extra_angles.extend([
            norm_angle(hint_yaw),
            norm_angle(hint_yaw + math.pi),
            norm_angle(hint_yaw + 0.5 * math.pi),
            norm_angle(hint_yaw - 0.5 * math.pi),
        ])

    angle_best = []
    for yw in angle_sweep:
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 2))
        x_hi = float(np.percentile(rx, 98))
        y_lo = float(np.percentile(ry, 2))
        y_hi = float(np.percentile(ry, 98))
        loc_pair = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
        ]
        sc_min = 1e9
        for lx0, ly0 in loc_pair:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, cap_c, w_out_c)
            if sc < sc_min:
                sc_min = sc
        angle_best.append((sc_min, yw))

    angle_best.sort(key=lambda item: item[0])
    promising_yaws = [item[1] for item in angle_best[:10]] + extra_angles

    coarse_candidates = []
    for yw in promising_yaws:
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 2))
        x_hi = float(np.percentile(rx, 98))
        y_lo = float(np.percentile(ry, 2))
        y_hi = float(np.percentile(ry, 98))
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
            (x_lo, y_lo + 0.025),
            (x_hi - 0.2, y_lo + 0.025),
            (x_hi - 0.2, y_hi - 0.1),
            (x_lo, y_hi - 0.1),
        ]
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, cap_c, w_out_c)
            coarse_candidates.append((sc, tx, ty, yw))

    coarse_candidates.sort(key=lambda item: item[0])
    distinct = []
    for sc, tx, ty, yw in coarse_candidates:
        is_dup = False
        for d_sc, d_tx, d_ty, d_yw in distinct:
            if abs(norm_angle(yw - d_yw)) < 0.25 and math.hypot(tx - d_tx, ty - d_ty) < 0.03:
                is_dup = True
                break
        if not is_dup:
            distinct.append((sc, tx, ty, yw))
            if len(distinct) >= 4:
                break

    best_score = 1e9
    best_tx = distinct[0][1]
    best_ty = distinct[0][2]
    best_yaw = distinct[0][3]
    for d_sc, d_tx, d_ty, d_yw in distinct:
        r_tx, r_ty, r_yaw, r_sc = refine_l_pose(d_tx, d_ty, d_yw, xy_fine, model_fine)
        tie_pen = 5e-6 if abs(r_yaw) > 1.25 else 0.0
        if r_sc + tie_pen < best_score:
            best_score = r_sc + tie_pen
            best_tx = r_tx
            best_ty = r_ty
            best_yaw = r_yaw

    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        bpts_raw = robot.color_points('blue')
        if bpts_raw is not None:
            bpts = np.asarray(bpts_raw, dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and len(bpts) >= 3:
                bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1), :3]
                if len(bpts) >= 3:
                    b_xy = np.median(bpts[:, :2], axis=0)
                    b_z = float(np.percentile(bpts[:, 2], 95) - 0.02)
                    ctx['cube_xyz'] = np.array([float(b_xy[0]), float(b_xy[1]), b_z], dtype=float)
                    ctx['cube_yaw'] = 0.0

    red_res = robot.find_color('red')
    hint_yaw = norm_angle(float(red_res[1])) if red_res is not None else None

    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 6:
            fit = fit_tool_pose(pts[:, :3], hint_yaw)
            if fit is not None:
                tool_xyz, tool_yaw = fit

    if tool_xyz is None and red_res is not None:
        r_xyz = np.array(red_res[0], dtype=float)
        r_yaw = norm_angle(float(red_res[1]))
        c = math.cos(r_yaw)
        s = math.sin(r_yaw)
        ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
        oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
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