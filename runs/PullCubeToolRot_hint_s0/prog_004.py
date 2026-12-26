def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_l_model(nx_s, ny_s, nx_h, ny_h, margin=0.002):
    xs = np.linspace(margin, 0.15 - margin, nx_s)
    ys = np.linspace(-0.025 + margin, 0.025 - margin, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.15 + margin, 0.2 - margin, nx_h)
    yh = np.linspace(-0.025 + margin, 0.1 - margin, ny_h)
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


def keep_main_cluster_xy(pts, cell=0.02):
    if len(pts) < 15:
        return pts
    min_x = float(np.min(pts[:, 0]))
    min_y = float(np.min(pts[:, 1]))
    ix = np.floor((pts[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - min_y) / cell).astype(np.int64)
    grid = {}
    for idx in range(len(pts)):
        key = (int(ix[idx]), int(iy[idx]))
        if key in grid:
            grid[key].append(idx)
        else:
            grid[key] = [idx]
    visited = set()
    best_indices = []
    for start_key in grid:
        if start_key in visited:
            continue
        queue = [start_key]
        visited.add(start_key)
        comp_indices = []
        head = 0
        while head < len(queue):
            cx, cy = queue[head]
            head += 1
            comp_indices.extend(grid[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in grid and nb not in visited:
                        visited.add(nb)
                        queue.append(nb)
        if len(comp_indices) > len(best_indices):
            best_indices = comp_indices
    if len(best_indices) >= 10:
        return pts[np.array(best_indices, dtype=np.int64)]
    return pts


def estimate_top_z(pts):
    z = pts[:, 2]
    z_hi = float(np.percentile(z, 98))
    z_lo = max(float(np.min(z)), z_hi - 0.03)
    band = z[(z >= z_lo) & (z <= z_hi + 0.005)]
    if len(band) < 10:
        return float(np.median(z))
    span = float(np.max(band)) - float(np.min(band))
    if span < 0.003:
        return float(np.median(band))
    n_bins = max(4, int(math.ceil(span / 0.003)))
    hist, edges = np.histogram(band, bins=n_bins)
    max_cnt = int(np.max(hist))
    chosen = int(np.argmax(hist))
    thresh = max(3, int(0.35 * max_cnt))
    for i in range(len(hist) - 1, -1, -1):
        if hist[i] >= thresh:
            chosen = i
            break
    mode_z = 0.5 * (float(edges[chosen]) + float(edges[chosen + 1]))
    near = band[np.abs(band - mode_z) <= 0.007]
    if len(near) >= 10:
        return float(np.median(near))
    return mode_z


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def score_local(lx0, ly0, rx, ry, model_xy, cap_sq):
    lx = rx - lx0
    ly = ry - ly0
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap_sq):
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
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))


def search_coarse_yaws(yaws, xy_coarse, model_coarse, cap_sq):
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    results = []
    for yaw in yaws:
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x1 = float(np.percentile(rx, 1))
        x99 = float(np.percentile(rx, 99))
        x4 = float(np.percentile(rx, 4))
        x96 = float(np.percentile(rx, 96))
        y1 = float(np.percentile(ry, 1))
        y99 = float(np.percentile(ry, 99))
        y4 = float(np.percentile(ry, 4))
        y96 = float(np.percentile(ry, 96))
        rx_mean = c * cx_mean + s * cy_mean
        ry_mean = -s * cx_mean + c * cy_mean
        ry_med = float(np.median(ry))

        loc_candidates = [
            (0.5 * (x1 + x99) - 0.1, 0.5 * (y1 + y99) - 0.0375),
            (0.5 * (x4 + x96) - 0.1, 0.5 * (y4 + y96) - 0.0375),
            (rx_mean - 0.12045, ry_mean - 0.01705),
            (x99 - 0.2, y1 + 0.025),
            (x99 - 0.2, y99 - 0.1),
            (x1, y1 + 0.025),
            (rx_mean - 0.12045, ry_med - 0.009375),
        ]

        best_sc = 1e9
        best_lx0 = 0.0
        best_ly0 = 0.0
        for lx0, ly0 in loc_candidates:
            sc = score_local(lx0, ly0, rx, ry, model_coarse, cap_sq)
            if sc < best_sc:
                best_sc = sc
                best_lx0 = lx0
                best_ly0 = ly0

        tx = c * best_lx0 - s * best_ly0
        ty = s * best_lx0 + c * best_ly0
        results.append((best_sc, tx, ty, yw))
    return results


def select_diverse_hypotheses(results, k=6):
    results_sorted = sorted(results, key=lambda item: item[0])
    chosen = []
    for item in results_sorted:
        sc, tx, ty, yw = item
        is_dup = False
        for c_sc, c_tx, c_ty, c_yw in chosen:
            dyaw = abs(norm_angle(yw - c_yw))
            dpos = math.hypot(tx - c_tx, ty - c_ty)
            if dyaw < 0.12 and dpos < 0.02:
                is_dup = True
                break
        if not is_dup:
            chosen.append(item)
            if len(chosen) >= k:
                break
    return chosen


def refine_pose(init_tx, init_ty, init_yaw, xy_fine, model_fine):
    best_tx = init_tx
    best_ty = init_ty
    best_yaw = init_yaw
    step_xy = 0.008
    step_yaw = 0.045
    cap_sq = 0.035 * 0.035
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine, cap_sq)

    for round_idx in range(8):
        if round_idx == 2:
            cap_sq = 0.020 * 0.020
            best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine, cap_sq)
        improved = True
        tries = 0
        while improved and tries < 3:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
                            continue
                        sc = score_l_pose(
                            cur_tx + dx, cur_ty + dy, cur_yaw + dyaw,
                            xy_fine, model_fine, cap_sq
                        )
                        if sc < best_score:
                            best_score = sc
                            best_tx = cur_tx + dx
                            best_ty = cur_ty + dy
                            best_yaw = cur_yaw + dyaw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5

    final_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine, 0.020 * 0.020)
    return final_score, best_tx, best_ty, norm_angle(best_yaw)


def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    pts = keep_main_cluster_xy(pts, cell=0.02)
    if len(pts) < 10:
        return None
    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.06]
    if len(pts) < 10:
        return None

    top_z = estimate_top_z(pts)
    top_pts = pts[(pts[:, 2] >= top_z - 0.010) & (pts[:, 2] <= top_z + 0.010)]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        z_hi = float(np.percentile(pts[:, 2], 95))
        upper = pts[pts[:, 2] >= z_hi - 0.018]
        use_pts = upper if len(upper) >= 15 else pts

    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.010)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    if len(xy_coarse) < 6 or len(xy_fine) < 8:
        return None

    model_coarse = make_l_model(11, 4, 4, 9, margin=0.005)
    model_fine = make_l_model(19, 7, 7, 16, margin=0.002)
    coarse_cap_sq = 0.035 * 0.035

    results = search_coarse_yaws(
        np.linspace(-1.25, 1.25, 65), xy_coarse, model_coarse, coarse_cap_sq
    )
    hypotheses = select_diverse_hypotheses(results, k=6)

    best_final = (1e9, 0.0, 0.0, 0.0)
    for sc, tx, ty, yw in hypotheses:
        cand = refine_pose(tx, ty, yw, xy_fine, model_fine)
        if cand[0] < best_final[0]:
            best_final = cand

    if best_final[0] > 0.00018:
        full_results = search_coarse_yaws(
            np.linspace(-math.pi, math.pi, 96, endpoint=False),
            xy_coarse, model_coarse, coarse_cap_sq
        )
        full_hyps = select_diverse_hypotheses(full_results, k=6)
        for sc, tx, ty, yw in full_hyps:
            cand = refine_pose(tx, ty, yw, xy_fine, model_fine)
            if cand[0] < best_final[0]:
                best_final = cand

    return np.array([best_final[1], best_final[2], tool_z], dtype=float), best_final[3]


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
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
            oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw

    if tool_xyz is not None and tool_yaw is not None:
        ctx['tool_xyz'] = tool_xyz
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