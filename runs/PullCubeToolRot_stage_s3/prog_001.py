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

def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)

def score_l_pose(tx, ty, yaw, xy_ds, model_xy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap = 0.04 * 0.04
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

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
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.05]
    if len(pts) < 10:
        return None
    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)
    best_score = 1000000000.0
    best_tx = float(np.mean(xy[:, 0])) - 0.12045
    best_ty = float(np.mean(xy[:, 1])) - 0.01705
    best_yaw = 0.0
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    for yaw in np.linspace(-1.31, 1.31, 51):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        loc_candidates = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705)]
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse)
            if sc < best_score:
                best_score = sc
                best_tx = tx
                best_ty = ty
                best_yaw = yw
    step_xy = 0.008
    step_yaw = 0.05
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    for round_idx in range(9):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                            continue
                        sc = score_l_pose(cur_tx + dx, cur_ty + dy, cur_yaw + dyaw, xy_fine, model_fine)
                        if sc < best_score:
                            best_score = sc
                            best_tx = cur_tx + dx
                            best_ty = cur_ty + dy
                            best_yaw = cur_yaw + dyaw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw))

def perceive(robot, ctx):

    def wrap_angle(a):
        return math.atan2(math.sin(a), math.cos(a))

    def downsample_2d(xy, cell):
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

    def build_model(inset, nsx, nsy, nhx, nhy, h_y_start):
        xs = np.linspace(inset, 0.2 - inset, nsx)
        ys = np.linspace(-0.025 + inset, 0.025 - inset, nsy)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        xh = np.linspace(0.15 + inset, 0.2 - inset, nhx)
        yh = np.linspace(h_y_start, 0.1 - inset, nhy)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        return np.vstack((shaft, head))

    def largest_xy_cluster(pts_in, cell):
        if len(pts_in) < 10:
            return pts_in
        min_x = float(np.min(pts_in[:, 0]))
        min_y = float(np.min(pts_in[:, 1]))
        ix = np.floor((pts_in[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((pts_in[:, 1] - min_y) / cell).astype(np.int64)
        buckets = {}
        for idx in range(len(pts_in)):
            k = (int(ix[idx]), int(iy[idx]))
            lst = buckets.get(k)
            if lst is None:
                buckets[k] = [idx]
            else:
                lst.append(idx)
        visited = set()
        best_indices = []
        for start in buckets:
            if start in visited:
                continue
            stack = [start]
            visited.add(start)
            comp = []
            while stack:
                cx, cy = stack.pop()
                comp.extend(buckets[cx, cy])
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        if ox == 0 and oy == 0:
                            continue
                        nk = (cx + ox, cy + oy)
                        if nk in buckets and nk not in visited:
                            visited.add(nk)
                            stack.append(nk)
            if len(comp) > len(best_indices):
                best_indices = comp
        if len(best_indices) >= 10:
            return pts_in[np.array(best_indices, dtype=np.int64)]
        return pts_in

    def estimate_top_z(z_vals):
        z_lo = float(np.min(z_vals))
        z_hi = float(np.max(z_vals))
        z_p95 = float(np.percentile(z_vals, 95))
        z_p98 = float(np.percentile(z_vals, 98))
        if z_hi - z_lo < 0.004:
            return float(np.median(z_vals))
        bin_w = 0.002
        nbins = max(3, min(200, int(math.ceil((z_hi - z_lo) / bin_w)) + 1))
        counts, edges = np.histogram(z_vals, bins=nbins, range=(z_lo, z_hi))
        centers = 0.5 * (edges[:-1] + edges[1:])
        if nbins >= 3:
            smooth = np.convolve(counts.astype(float), np.array([1.0, 1.0, 1.0]), mode='same')
        else:
            smooth = counts.astype(float)
        max_s = float(np.max(smooth))
        peak_z = z_p95
        found = False
        for bi in range(len(centers) - 1, -1, -1):
            if smooth[bi] >= 0.25 * max_s and float(centers[bi]) >= z_p98 - 0.025:
                peak_z = float(centers[bi])
                found = True
                break
        if not found:
            peak_z = float(centers[int(np.argmax(smooth))])
        band = z_vals[np.abs(z_vals - peak_z) <= 0.008]
        if len(band) >= 10:
            return float(np.median(band))
        return z_p95

    def eval_pose(tx, ty, yaw, xy_ds, model_xy, cap_sq):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d1x = np.maximum(np.maximum(0.0 - lx, lx - 0.2), 0.0)
        d1y = np.maximum(np.maximum(-0.025 - ly, ly - 0.025), 0.0)
        d1sq = d1x * d1x + d1y * d1y
        d2x = np.maximum(np.maximum(0.15 - lx, lx - 0.2), 0.0)
        d2y = np.maximum(np.maximum(0.0 - ly, ly - 0.1), 0.0)
        d2sq = d2x * d2x + d2y * d2y
        d_out_sq = np.minimum(np.minimum(d1sq, d2sq), cap_sq)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
        return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def search_yaws(yaw_grid, xy_ds, model_xy, cap_sq, n_seeds):
        cx_mean = float(np.mean(xy_ds[:, 0]))
        cy_mean = float(np.mean(xy_ds[:, 1]))
        records = []
        for yaw in yaw_grid:
            yw = float(yaw)
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_ds[:, 0] + s * xy_ds[:, 1]
            ry = -s * xy_ds[:, 0] + c * xy_ds[:, 1]
            x_lo = float(np.percentile(rx, 1))
            x_hi = float(np.percentile(rx, 99))
            y_lo = float(np.percentile(ry, 1))
            y_hi = float(np.percentile(ry, 99))
            rm_x = c * cx_mean + s * cy_mean
            rm_y = -s * cx_mean + c * cy_mean
            loc_candidates = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (rm_x - 0.1204545, rm_y - 0.0170455), (x_hi - 0.2, y_hi - 0.1), (x_lo, y_lo + 0.025), (x_hi - 0.2, y_lo + 0.025)]
            y_best_sc = 1000000000.0
            y_best = None
            for lx0, ly0 in loc_candidates:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                sc = eval_pose(tx, ty, yw, xy_ds, model_xy, cap_sq)
                if sc < y_best_sc:
                    y_best_sc = sc
                    y_best = (sc, tx, ty, yw)
            if y_best is not None:
                records.append(y_best)
        records.sort(key=lambda item: item[0])
        seeds = []
        for rec in records:
            if len(seeds) >= n_seeds:
                break
            far = True
            for prev in seeds:
                if abs(wrap_angle(rec[3] - prev[3])) < 0.14:
                    far = False
                    break
            if far or len(seeds) == 0:
                seeds.append(rec)
        return seeds

    def refine_pose(tx, ty, yaw, xy_ds, model_xy, cap_sq, step_xy, step_yaw, n_rounds, max_tries):
        best_tx = tx
        best_ty = ty
        best_yaw = yaw
        best_sc = eval_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap_sq)
        sxy = step_xy
        syaw = step_yaw
        for round_idx in range(n_rounds):
            improved = True
            tries = 0
            while improved and tries < max_tries:
                improved = False
                tries += 1
                cur_tx = best_tx
                cur_ty = best_ty
                cur_yaw = best_yaw
                for dx in (-sxy, 0.0, sxy):
                    for dy in (-sxy, 0.0, sxy):
                        for dyaw in (-syaw, 0.0, syaw):
                            if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                                continue
                            sc = eval_pose(cur_tx + dx, cur_ty + dy, cur_yaw + dyaw, xy_ds, model_xy, cap_sq)
                            if sc < best_sc:
                                best_sc = sc
                                best_tx = cur_tx + dx
                                best_ty = cur_ty + dy
                                best_yaw = cur_yaw + dyaw
                                improved = True
            sxy *= 0.5
            syaw *= 0.5
        return (best_sc, best_tx, best_ty, best_yaw)
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            pts = pts[:, :3]
            finite = np.all(np.isfinite(pts), axis=1)
            pts = pts[finite]
            if len(pts) >= 10:
                med_xy = np.median(pts[:, :2], axis=0)
                r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
                pts = pts[r_xy < 0.35]
            if len(pts) >= 10:
                pts = largest_xy_cluster(pts, 0.03)
            if len(pts) >= 10:
                med_z = float(np.median(pts[:, 2]))
                pts = pts[np.abs(pts[:, 2] - med_z) < 0.08]
            if len(pts) >= 10:
                z_top = estimate_top_z(pts[:, 2])
                tool_z = z_top - 0.025
                top_pts = pts[(pts[:, 2] >= z_top - 0.018) & (pts[:, 2] <= z_top + 0.018)]
                if len(top_pts) >= 20:
                    use_pts = top_pts
                else:
                    use_pts = pts
                xy = use_pts[:, :2]
                xy_coarse = downsample_2d(xy, 0.01)
                if len(xy_coarse) < 10:
                    xy_coarse = xy
                xy_fine = downsample_2d(xy, 0.006)
                if len(xy_fine) < 10:
                    xy_fine = xy
                model_coarse = build_model(0.005, 16, 4, 4, 6, 0.032)
                model_fine = build_model(0.003, 25, 6, 6, 9, 0.03)
                cap_coarse = 0.03 * 0.03
                cap_fine = 0.025 * 0.025
                primary_yaws = np.linspace(-1.31, 1.31, 61)
                seeds = search_yaws(primary_yaws, xy_coarse, model_coarse, cap_coarse, 5)
                best_sol = (1000000000.0, float(np.mean(xy[:, 0])) - 0.1204545, float(np.mean(xy[:, 1])) - 0.0170455, 0.0)
                for sc0, tx0, ty0, yw0 in seeds:
                    cand = refine_pose(tx0, ty0, yw0, xy_fine, model_fine, cap_fine, 0.01, 0.06, 4, 3)
                    if cand[0] < best_sol[0]:
                        best_sol = cand
                if best_sol[0] > 0.0003:
                    extra_yaws = np.concatenate((np.linspace(-math.pi, -1.35, 22), np.linspace(1.35, math.pi, 22)))
                    extra_seeds = search_yaws(extra_yaws, xy_coarse, model_coarse, cap_coarse, 3)
                    for sc0, tx0, ty0, yw0 in extra_seeds:
                        cand = refine_pose(tx0, ty0, yw0, xy_fine, model_fine, cap_fine, 0.01, 0.06, 4, 3)
                        if cand[0] < best_sol[0]:
                            best_sol = cand
                best_sol = refine_pose(best_sol[1], best_sol[2], best_sol[3], xy_fine, model_fine, cap_fine, 0.0015, 0.008, 4, 4)
                tool_xyz = np.array([best_sol[1], best_sol[2], tool_z], dtype=float)
                tool_yaw = wrap_angle(best_sol[3])
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = wrap_angle(float(red_res[1]))
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.1204545 - s * 0.0170455)
            oy = float(r_xyz[1]) - (s * 0.1204545 + c * 0.0170455)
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
    hover_levels = [z_grasp + 0.1, z_grasp + 0.075]
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15]
    pocket_candidates = [(0.112, 0.0625), (0.116, 0.0625), (0.12, 0.0625), (0.124, 0.0625), (0.112, 0.058)]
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
    if dist < 1e-06:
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
    gap = max(0.0, 0.15 - lx_c - 0.02)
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