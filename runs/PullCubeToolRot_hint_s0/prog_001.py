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


def extract_tool_cluster(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    cell = 0.025
    xy = pts[:, :2]
    med_xy = np.median(xy, axis=0)
    r_xy = np.linalg.norm(xy - med_xy, axis=1)
    if float(np.max(r_xy)) > 1.2:
        pts_near = pts[r_xy < 0.8]
        if len(pts_near) >= 10:
            pts = pts_near
            xy = pts[:, :2]
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    voxel_to_indices = {}
    for idx in range(len(pts)):
        key = (int(ix[idx]), int(iy[idx]))
        if key in voxel_to_indices:
            voxel_to_indices[key].append(idx)
        else:
            voxel_to_indices[key] = [idx]
    visited = set()
    best_comp = None
    best_score = -1.0
    for key0 in voxel_to_indices:
        if key0 in visited:
            continue
        stack = [key0]
        visited.add(key0)
        comp_indices = []
        while stack:
            ci, cj = stack.pop()
            comp_indices.extend(voxel_to_indices[(ci, cj)])
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    nb = (ci + di, cj + dj)
                    if nb in voxel_to_indices and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if len(comp_indices) < 10:
            continue
        comp_pts = pts[np.asarray(comp_indices, dtype=np.int64)]
        span_x = float(np.max(comp_pts[:, 0]) - np.min(comp_pts[:, 0]))
        span_y = float(np.max(comp_pts[:, 1]) - np.min(comp_pts[:, 1]))
        diag = math.hypot(span_x, span_y)
        size_bonus = math.exp(-((diag - 0.235) / 0.12) ** 2)
        sc = float(len(comp_pts)) * (0.25 + 0.75 * size_bonus)
        if sc > best_score:
            best_score = sc
            best_comp = comp_pts
    if best_comp is not None:
        return best_comp
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    kept = pts[r_xy < 0.35]
    return kept if len(kept) >= 10 else None


def select_top_surface(pts):
    z = pts[:, 2]
    z_min = float(np.min(z))
    z_max = float(np.max(z))
    if z_max - z_min < 0.015:
        return pts, float(np.median(z))
    z_p2 = float(np.percentile(z, 2))
    z_p98 = float(np.percentile(z, 98))
    z_lo = max(z_min, z_p2 - 0.01)
    z_hi = min(z_max, z_p98 + 0.01)
    if z_hi <= z_lo + 1e-6:
        return pts, float(np.median(z))
    bin_w = 0.006
    n_bins = max(1, int(math.ceil((z_hi - z_lo) / bin_w)))
    if n_bins > 80:
        n_bins = 80
    hist, edges = np.histogram(z, bins=n_bins, range=(z_lo, z_hi))
    max_cnt = int(np.max(hist))
    top_bin = int(np.argmax(hist))
    thresh = max(5, int(0.25 * max_cnt))
    for idx in range(len(hist) - 1, -1, -1):
        if int(hist[idx]) >= thresh:
            top_bin = idx
            break
    z_peak = 0.5 * float(edges[top_bin] + edges[top_bin + 1])
    peak_pts = z[np.abs(z - z_peak) <= 0.008]
    if len(peak_pts) >= 10:
        z_top = float(np.median(peak_pts))
    else:
        z_top = z_peak
    top_pts = pts[(z >= z_top - 0.015) & (z <= z_top + 0.012)]
    if len(top_pts) >= 20:
        return top_pts, z_top
    band_pts = pts[(z >= z_top - 0.058) & (z <= z_top + 0.015)]
    if len(band_pts) >= 10:
        return band_pts, z_top
    return pts, z_top


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def make_dist_grid(xy_pts, cell=0.003, pad=0.05):
    if len(xy_pts) == 0:
        return None
    x_min = float(np.min(xy_pts[:, 0])) - pad
    y_min = float(np.min(xy_pts[:, 1])) - pad
    x_max = float(np.max(xy_pts[:, 0])) + pad
    y_max = float(np.max(xy_pts[:, 1])) + pad
    nx = int(math.ceil((x_max - x_min) / cell)) + 1
    ny = int(math.ceil((y_max - y_min) / cell)) + 1
    if nx > 220 or ny > 220:
        return None
    gx = x_min + np.arange(nx, dtype=float) * cell
    gy = y_min + np.arange(ny, dtype=float) * cell
    px = xy_pts[:, 0]
    py = xy_pts[:, 1]
    dy_all = gy[:, np.newaxis] - py[np.newaxis, :]
    dy_sq_all = dy_all * dy_all
    dist_sq = np.empty((nx, ny), dtype=float)
    for ii in range(nx):
        dx = gx[ii] - px
        dist_sq[ii, :] = np.min(dx[np.newaxis, :] * dx[np.newaxis, :] + dy_sq_all, axis=1)
    return dist_sq, x_min, y_min, cell, nx, ny


def score_l_pose_grid(tx, ty, yaw, xy_ds, model_xy, grid_info, cap_sq):
    dist_sq, x_min, y_min, cell, nx, ny = grid_info
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
    mx = tx + c * model_xy[:, 0] - s * model_xy[:, 1]
    my = ty + s * model_xy[:, 0] + c * model_xy[:, 1]
    ix = np.rint((mx - x_min) / cell).astype(np.int64)
    iy = np.rint((my - y_min) / cell).astype(np.int64)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    d_m2p_sq = np.full(len(model_xy), cap_sq, dtype=float)
    if np.any(valid):
        d_m2p_sq[valid] = np.minimum(dist_sq[ix[valid], iy[valid]], cap_sq)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))


def score_l_pose_exact(tx, ty, yaw, xy_ds, model_xy, cap_sq):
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


def pose_from_centroid(wcx, wcy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = wcx - (c * 0.1204545 - s * 0.0170455)
    ty = wcy - (s * 0.1204545 + c * 0.0170455)
    return tx, ty


def centroid_from_pose(tx, ty, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    wcx = tx + (c * 0.1204545 - s * 0.0170455)
    wcy = ty + (s * 0.1204545 + c * 0.0170455)
    return wcx, wcy


def search_yaws(yaw_grid, xy_coarse, model_coarse, grid_info, cap_sq):
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    candidates = []
    for yaw in yaw_grid:
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        x_lo3 = float(np.percentile(rx, 3))
        x_hi3 = float(np.percentile(rx, 97))
        y_lo3 = float(np.percentile(ry, 3))
        y_hi3 = float(np.percentile(ry, 97))
        loc_candidates = (
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (0.5 * (x_lo3 + x_hi3) - 0.1, 0.5 * (y_lo3 + y_hi3) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.1204545, -s * cx_mean + c * cy_mean - 0.0170455),
            (x_hi - 0.2, y_lo + 0.025),
            (x_hi - 0.2, y_hi - 0.1),
            (x_lo, y_lo + 0.025),
            (x_lo, y_hi - 0.1),
        )
        yaw_best_sc = 1e9
        yaw_best_tx = 0.0
        yaw_best_ty = 0.0
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            if grid_info is not None:
                sc = score_l_pose_grid(tx, ty, yw, xy_coarse, model_coarse, grid_info, cap_sq)
            else:
                sc = score_l_pose_exact(tx, ty, yw, xy_coarse, model_coarse, cap_sq)
            if sc < yaw_best_sc:
                yaw_best_sc = sc
                yaw_best_tx = tx
                yaw_best_ty = ty
        candidates.append((yaw_best_sc, yaw_best_tx, yaw_best_ty, yw))
    candidates.sort(key=lambda item: item[0])
    return candidates


def pick_diverse_candidates(candidates, max_n=8):
    chosen = []
    for sc, tx, ty, yw in candidates:
        too_close = False
        for osc, otx, oty, oyw in chosen:
            dxy = math.hypot(tx - otx, ty - oty)
            dyw = abs(norm_angle(yw - oyw))
            if dxy < 0.018 and dyw < 0.09:
                too_close = True
                break
        if not too_close:
            chosen.append((sc, tx, ty, yw))
            if len(chosen) >= max_n:
                break
    return chosen


def refine_centroid_cd(tx0, ty0, yaw0, xy_ds, model_xy, grid_info, cap_sq, step_xy, step_yaw, n_rounds, use_exact):
    wcx, wcy = centroid_from_pose(tx0, ty0, yaw0)
    best_yaw = norm_angle(yaw0)
    best_tx, best_ty = pose_from_centroid(wcx, wcy, best_yaw)
    if use_exact or grid_info is None:
        best_sc = score_l_pose_exact(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap_sq)
    else:
        best_sc = score_l_pose_grid(best_tx, best_ty, best_yaw, xy_ds, model_xy, grid_info, cap_sq)
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < 5:
            improved = False
            tries += 1
            cur_cx = wcx
            cur_cy = wcy
            cur_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
                            continue
                        ncx = cur_cx + dx
                        ncy = cur_cy + dy
                        nyaw = cur_yaw + dyaw
                        ntx, nty = pose_from_centroid(ncx, ncy, nyaw)
                        if use_exact or grid_info is None:
                            sc = score_l_pose_exact(ntx, nty, nyaw, xy_ds, model_xy, cap_sq)
                        else:
                            sc = score_l_pose_grid(ntx, nty, nyaw, xy_ds, model_xy, grid_info, cap_sq)
                        if sc < best_sc:
                            best_sc = sc
                            wcx = ncx
                            wcy = ncy
                            best_yaw = nyaw
                            best_tx = ntx
                            best_ty = nty
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_sc, best_tx, best_ty, norm_angle(best_yaw)


def fit_tool_pose(pts):
    cluster = extract_tool_cluster(pts)
    if cluster is None or len(cluster) < 10:
        return None
    use_pts, z_top = select_top_surface(cluster)
    tool_z = z_top - 0.025
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    if len(xy_coarse) < 8:
        xy_coarse = xy
    if len(xy_fine) < 8:
        xy_fine = xy
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)

    grid_info = make_dist_grid(xy_fine, cell=0.003, pad=0.05)
    cap_coarse = 0.05 * 0.05
    cap_fine = 0.025 * 0.025

    cands = search_yaws(np.linspace(-1.31, 1.31, 73), xy_coarse, model_coarse, grid_info, cap_coarse)
    if len(cands) == 0:
        return None
    if cands[0][0] > 0.00018:
        full_cands = search_yaws(np.linspace(-math.pi, math.pi, 73), xy_coarse, model_coarse, grid_info, cap_coarse)
        cands.extend(full_cands)
        cands.sort(key=lambda item: item[0])

    seeds = pick_diverse_candidates(cands, max_n=8)

    best_seed_sc = 1e9
    best_tx = seeds[0][1]
    best_ty = seeds[0][2]
    best_yaw = seeds[0][3]
    for sc0, tx0, ty0, yaw0 in seeds:
        sc, tx, ty, yw = refine_centroid_cd(
            tx0, ty0, yaw0, xy_fine, model_fine, grid_info, cap_fine, 0.008, 0.05, 4, False
        )
        if sc < best_seed_sc:
            best_seed_sc = sc
            best_tx = tx
            best_ty = ty
            best_yaw = yw

    sc, best_tx, best_ty, best_yaw = refine_centroid_cd(
        best_tx, best_ty, best_yaw, xy_fine, model_fine, None, cap_fine, 0.003, 0.02, 6, True
    )
    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        blue_pts = robot.color_points('blue')
        if blue_pts is not None:
            bpts = np.asarray(blue_pts, dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and len(bpts) > 0:
                bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1)]
                if len(bpts) > 0:
                    ctx['cube_xyz'] = np.array(
                        [float(np.median(bpts[:, 0])), float(np.median(bpts[:, 1])), 0.02], dtype=float
                    )
                    ctx['cube_yaw'] = 0.0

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
            ox = float(r_xyz[0]) - (c * 0.1204545 - s * 0.0170455)
            oy = float(r_xyz[1]) - (s * 0.1204545 + c * 0.0170455)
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