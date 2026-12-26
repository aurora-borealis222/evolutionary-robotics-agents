def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_l_model(nx_s, ny_s, nx_h, ny_h, inset):
    xs = np.linspace(inset, 0.15 - inset, nx_s)
    ys = np.linspace(-0.025 + inset, 0.025 - inset, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.15 + inset, 0.2 - inset, nx_h)
    yh = np.linspace(-0.025 + inset, 0.1 - inset, ny_h)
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


def largest_component_2d(pts_xyz, cell):
    xy = pts_xyz[:, :2]
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    cells = {}
    for idx in range(len(xy)):
        key = (int(ix[idx]), int(iy[idx]))
        if key in cells:
            cells[key].append(idx)
        else:
            cells[key] = [idx]
    visited = set()
    best_indices = []
    for start_key in cells:
        if start_key in visited:
            continue
        stack = [start_key]
        visited.add(start_key)
        comp = []
        while stack:
            cx, cy = stack.pop()
            comp.extend(cells[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nk = (cx + dx, cy + dy)
                    if nk in cells and nk not in visited:
                        visited.add(nk)
                        stack.append(nk)
        if len(comp) > len(best_indices):
            best_indices = comp
    return pts_xyz[np.array(best_indices, dtype=np.int64)]


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def centroid_to_origin(cx, cy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    return cx - (c * 0.12045 - s * 0.01705), cy - (s * 0.12045 + c * 0.01705)


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap):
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
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))


def refine_pose(tx0, ty0, yaw0, xy_ds, model_xy, cap, step_xy, step_yaw, n_rounds):
    c0 = math.cos(yaw0)
    s0 = math.sin(yaw0)
    best_cx = tx0 + c0 * 0.12045 - s0 * 0.01705
    best_cy = ty0 + s0 * 0.12045 + c0 * 0.01705
    best_yaw = yaw0
    best_score = score_l_pose(tx0, ty0, yaw0, xy_ds, model_xy, cap)
    offsets = (
        (-1.0, 0.0), (1.0, 0.0),
        (0.0, -1.0), (0.0, 1.0),
        (-1.0, -1.0), (-1.0, 1.0),
        (1.0, -1.0), (1.0, 1.0),
    )
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < 6:
            improved = False
            tries += 1
            cur_cx = best_cx
            cur_cy = best_cy
            cur_yaw = best_yaw
            for ox, oy in offsets:
                ncx = cur_cx + ox * step_xy
                ncy = cur_cy + oy * step_xy
                tx, ty = centroid_to_origin(ncx, ncy, cur_yaw)
                sc = score_l_pose(tx, ty, cur_yaw, xy_ds, model_xy, cap)
                if sc < best_score:
                    best_score = sc
                    best_cx = ncx
                    best_cy = ncy
                    best_yaw = cur_yaw
                    improved = True
            cur_cx = best_cx
            cur_cy = best_cy
            cur_yaw = best_yaw
            for dyaw in (-step_yaw, step_yaw):
                ny = cur_yaw + dyaw
                tx, ty = centroid_to_origin(cur_cx, cur_cy, ny)
                sc = score_l_pose(tx, ty, ny, xy_ds, model_xy, cap)
                if sc < best_score:
                    best_score = sc
                    best_cx = cur_cx
                    best_cy = cur_cy
                    best_yaw = ny
                    improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    best_tx, best_ty = centroid_to_origin(best_cx, best_cy, best_yaw)
    return best_tx, best_ty, norm_angle(best_yaw), best_score


def search_yaws(yaws, xy_coarse, model_coarse, cap):
    results = []
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    for yaw in yaws:
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        rx_mean = c * cx_mean + s * cy_mean
        ry_mean = -s * cx_mean + c * cy_mean
        loc_candidates = (
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (rx_mean - 0.12045, ry_mean - 0.01705),
            (x_hi - 0.2, y_lo + 0.025),
            (x_lo, y_hi - 0.1),
            (x_hi - 0.2, y_hi - 0.1),
            (x_lo, y_lo + 0.025),
        )
        best_sc = 1e9
        best_pose = (0.0, 0.0, yw)
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, cap)
            if sc < best_sc:
                best_sc = sc
                best_pose = (tx, ty, yw)
        results.append((best_sc, best_pose[0], best_pose[1], best_pose[2]))
    return results


def estimate_top_z(pts_z):
    z_min = float(np.min(pts_z))
    z_max = float(np.max(pts_z))
    if z_max - z_min < 0.008:
        return float(np.median(pts_z))
    bin_w = 0.003
    n_bins = max(3, int(math.ceil((z_max - z_min) / bin_w)) + 1)
    edges = np.linspace(z_min, z_max + bin_w, n_bins + 1)
    counts, hist_edges = np.histogram(pts_z, bins=edges)
    smoothed = np.zeros(len(counts), dtype=float)
    for i in range(len(counts)):
        lo = max(0, i - 1)
        hi = min(len(counts), i + 2)
        smoothed[i] = float(np.sum(counts[lo:hi]))
    max_cnt = float(np.max(smoothed))
    if max_cnt <= 0.0:
        return float(np.percentile(pts_z, 95))
    thresh = 0.35 * max_cnt
    chosen = int(np.argmax(smoothed))
    for i in range(len(smoothed) - 1, -1, -1):
        if smoothed[i] >= thresh:
            chosen = i
            break
    return 0.5 * float(hist_edges[chosen] + hist_edges[chosen + 1])


def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.35]
    if len(pts) < 10:
        return None
    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.08]
    if len(pts) < 10:
        return None

    pts = largest_component_2d(pts, 0.025)
    if len(pts) < 10:
        return None

    z_top_peak = estimate_top_z(pts[:, 2])
    top_pts = pts[np.abs(pts[:, 2] - z_top_peak) <= 0.012]
    if len(top_pts) >= 20:
        tool_z = float(np.median(top_pts[:, 2]) - 0.025)
    else:
        z_95 = float(np.percentile(pts[:, 2], 95))
        near_top = pts[pts[:, 2] >= z_95 - 0.015]
        if len(near_top) >= 10:
            tool_z = float(np.median(near_top[:, 2]) - 0.025)
        else:
            tool_z = z_95 - 0.025

    band_pts = pts[(pts[:, 2] >= z_top_peak - 0.04) & (pts[:, 2] <= z_top_peak + 0.015)]
    if len(band_pts) >= 20:
        use_pts = band_pts
    else:
        use_pts = pts
    xy = use_pts[:, :2]

    xy_coarse = voxel_downsample_2d(xy, 0.010)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    if len(xy_fine) > 650:
        xy_fine = voxel_downsample_2d(xy, 0.006)
    model_coarse = make_l_model(12, 4, 4, 10, 0.003)
    model_fine = make_l_model(21, 7, 7, 18, 0.002)

    cap_coarse = 0.04 * 0.04
    cap_fine = 0.025 * 0.025

    coarse_results = search_yaws(np.linspace(-1.35, 1.35, 55), xy_coarse, model_coarse, cap_coarse)
    coarse_results.sort(key=lambda item: item[0])

    if coarse_results[0][0] > 0.0005:
        extra_neg = np.linspace(-math.pi, -1.43, 24)
        extra_pos = np.linspace(1.43, math.pi, 24)
        extra_yaws = np.concatenate((extra_neg, extra_pos))
        coarse_results.extend(search_yaws(extra_yaws, xy_coarse, model_coarse, cap_coarse))
        coarse_results.sort(key=lambda item: item[0])

    hypotheses = []
    for sc, tx, ty, yw in coarse_results:
        distinct = True
        for h_sc, h_tx, h_ty, h_yw in hypotheses:
            if abs(norm_angle(yw - h_yw)) < 0.25 and math.hypot(tx - h_tx, ty - h_ty) < 0.04:
                distinct = False
                break
        if distinct:
            hypotheses.append((sc, tx, ty, yw))
            if len(hypotheses) >= 6:
                break

    coarse_refined = []
    for sc, tx, ty, yw in hypotheses:
        r_tx, r_ty, r_yw, r_sc = refine_pose(
            tx, ty, yw, xy_coarse, model_coarse, cap_coarse, 0.012, 0.06, 4
        )
        coarse_refined.append((r_sc, r_tx, r_ty, r_yw))
    coarse_refined.sort(key=lambda item: item[0])

    best_score = 1e9
    best_tx = coarse_refined[0][1]
    best_ty = coarse_refined[0][2]
    best_yaw = coarse_refined[0][3]

    for r_sc, r_tx, r_ty, r_yw in coarse_refined[:2]:
        f_tx, f_ty, f_yw, f_sc = refine_pose(
            r_tx, r_ty, r_yw, xy_fine, model_fine, cap_fine, 0.008, 0.04, 6
        )
        if f_sc < best_score:
            best_score = f_sc
            best_tx = f_tx
            best_ty = f_ty
            best_yaw = f_yw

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
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
            oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw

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