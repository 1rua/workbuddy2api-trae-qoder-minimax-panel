package minimax

import (
	"math"
	"testing"
	"time"
)

// testPool 构造一个用内存账号直接填充的号池（绕过文件读取）。
func testPool(accs ...*Account) *Pool {
	p := NewPool(PoolOptions{MaxPerAccount: 2})
	p.state = nil
	p.byID = map[string]*acctState{}
	for _, a := range accs {
		st := &acctState{acc: a, modelBlocks: map[string]*ModelBlock{}}
		p.state = append(p.state, st)
		p.byID[a.ID] = st
	}
	return p
}

func mkAcc(id, label, region string) *Account {
	return &Account{
		ID: id, Label: label, Region: region,
		AccessToken: "tok-" + id,
		// 未来时间：避免测试里触发续期网络调用。
		ExpiresAtMs: time.Now().Add(24 * time.Hour).UnixMilli(),
	}
}

// TestPickRotatesAcrossAccounts 验证轮询会分散到不同账号（不总打同一个）。
func TestPickRotatesAcrossAccounts(t *testing.T) {
	p := testPool(
		mkAcc("a", "A", RegionCN),
		mkAcc("b", "B", RegionCN),
		mkAcc("c", "C", RegionCN),
	)
	seen := map[string]int{}
	for i := 0; i < 60; i++ {
		acc := p.Pick(PickOptions{})
		if acc == nil {
			t.Fatalf("第 %d 次选号返回 nil", i)
		}
		seen[acc.ID]++
		// 模拟占用后立刻归还，让下一次能选别的（Pick 不改在途，需手动推进 lastUsed）。
		p.mu.Lock()
		st := p.byID[acc.ID]
		st.lastUsed = time.Now()
		p.seq++
		st.usedSeq = p.seq
		p.mu.Unlock()
	}
	if len(seen) != 3 {
		t.Fatalf("期望 3 个账号都被选中，实际 %d 个：%v", len(seen), seen)
	}
	// 分布不能极端倾斜（任一账号不应超过 80%）。
	for id, n := range seen {
		if float64(n)/60.0 > 0.8 {
			t.Errorf("账号 %s 被选中 %d/60 次，分布过于集中", id, n)
		}
	}
}

// TestPickRespectsRegion 验证区域过滤（cn 号不能接 global 请求）。
func TestPickRespectsRegion(t *testing.T) {
	p := testPool(
		mkAcc("cn1", "CN", RegionCN),
		mkAcc("gl1", "GL", RegionGlobal),
	)
	acc := p.Pick(PickOptions{Region: RegionGlobal})
	if acc == nil || acc.ID != "gl1" {
		t.Fatalf("global 请求应选中 gl1，实际 %v", acc)
	}
	acc = p.Pick(PickOptions{Region: RegionCN})
	if acc == nil || acc.ID != "cn1" {
		t.Fatalf("cn 请求应选中 cn1，实际 %v", acc)
	}
}

// TestPickExcludes 验证排除表（失败转移：不重复试同一个号）。
func TestPickExcludes(t *testing.T) {
	p := testPool(mkAcc("a", "A", RegionCN), mkAcc("b", "B", RegionCN))
	ex := map[string]bool{"a": true}
	for i := 0; i < 10; i++ {
		acc := p.Pick(PickOptions{Exclude: ex})
		if acc == nil {
			t.Fatal("应仍能选到 b")
		}
		if acc.ID == "a" {
			t.Fatal("被排除的 a 不该被选中")
		}
	}
}

// TestCooldownBlocksPick 验证冷却中的账号不再被选中。
func TestCooldownBlocksPick(t *testing.T) {
	p := testPool(mkAcc("a", "A", RegionCN))
	p.MarkFailure("a", CoolHard, "", "401 unauthorized")
	if acc := p.Pick(PickOptions{}); acc != nil {
		t.Fatalf("冷却中不应选到账号，实际选中 %s", acc.ID)
	}
	// 冷却过期后恢复。
	p.mu.Lock()
	p.byID["a"].cooldownUntil = time.Now().Add(-time.Second)
	p.mu.Unlock()
	if acc := p.Pick(PickOptions{}); acc == nil {
		t.Fatal("冷却过期后应能选中")
	}
}

// TestInFlightCap 验证单账号并发上限。
func TestInFlightCap(t *testing.T) {
	p := testPool(mkAcc("a", "A", RegionCN))
	// 上限 2：占满后选不到。
	p.mu.Lock()
	p.byID["a"].inFlight = 2
	p.mu.Unlock()
	if acc := p.Pick(PickOptions{}); acc != nil {
		t.Fatal("在途已满不应选中")
	}
	p.mu.Lock()
	p.byID["a"].inFlight = 1
	p.mu.Unlock()
	if acc := p.Pick(PickOptions{}); acc == nil {
		t.Fatal("未满载应能选中")
	}
}

// TestRelease 验证归还名额。
func TestRelease(t *testing.T) {
	p := testPool(mkAcc("a", "A", RegionCN))
	p.mu.Lock()
	p.byID["a"].inFlight = 2
	p.mu.Unlock()
	p.Release("a")
	p.mu.RLock()
	n := p.byID["a"].inFlight
	p.mu.RUnlock()
	if n != 1 {
		t.Fatalf("Release 后在途应为 1，实际 %d", n)
	}
	// 多余 Release 不应把计数压成负数。
	p.Release("a")
	p.Release("a")
	p.mu.RLock()
	n = p.byID["a"].inFlight
	p.mu.RUnlock()
	if n != 0 {
		t.Fatalf("Release 不应产生负数，实际 %d", n)
	}
}

// TestModelLevelCooldown 验证模型级冷却只封模型、不封账号。
func TestModelLevelCooldown(t *testing.T) {
	p := testPool(mkAcc("a", "A", RegionCN))
	// 11102 = 模型不可用 → 模型级冷却。
	p.MarkFailure("a", CoolSoft, "MiniMax-M3", "code 11102 model not available")

	// 该模型不可选。
	if acc := p.Pick(PickOptions{Model: "MiniMax-M3"}); acc != nil {
		t.Fatal("模型冷却中，同模型不应选中")
	}
	// 换模型仍可选（关键语义：不因一个模型坏了封整个号）。
	if acc := p.Pick(PickOptions{Model: "MiniMax-M3.1-Flash"}); acc == nil {
		t.Fatal("换模型应仍可选（模型级冷却不该封账号）")
	}
	// 账号整体也未进冷却。
	p.mu.RLock()
	cooling := time.Now().Before(p.byID["a"].cooldownUntil)
	p.mu.RUnlock()
	if cooling {
		t.Fatal("模型级错误不应让整个账号进入冷却")
	}
}

// TestBreaker 验证连续失败触发熔断。
func TestBreaker(t *testing.T) {
	p := testPool(mkAcc("a", "A", RegionCN))
	p.opts.BreakerLimit = 3
	// 非模型级错误连续三次 → 熔断。
	for i := 0; i < 3; i++ {
		p.MarkFailure("a", CoolSoft, "", "HTTP 500 boom")
	}
	p.mu.RLock()
	tripped := time.Now().Before(p.byID["a"].trippedUntil)
	p.mu.RUnlock()
	if !tripped {
		t.Fatal("连续 3 次失败后应进入熔断")
	}
	// 熔断期内不可选。
	if acc := p.Pick(PickOptions{}); acc != nil {
		t.Fatal("熔断中不应选中")
	}
	// 成功后解熔断。
	p.MarkSuccess("a")
	p.mu.RLock()
	stillTripped := time.Now().Before(p.byID["a"].trippedUntil)
	failures := p.byID["a"].failures
	p.mu.RUnlock()
	if stillTripped || failures != 0 {
		t.Fatalf("MarkSuccess 后应清熔断与失败计数，tripped=%v failures=%d", stillTripped, failures)
	}
}

// TestStickyPreferred 验证粘性命中优先。
func TestStickyPreferred(t *testing.T) {
	p := testPool(
		mkAcc("a", "A", RegionCN),
		mkAcc("b", "B", RegionCN),
	)
	// 连续 20 次带粘性 b：应恒为 b。
	for i := 0; i < 20; i++ {
		acc := p.Pick(PickOptions{StickyID: "b"})
		if acc == nil {
			t.Fatal("粘性选号不应返回 nil")
		}
		if acc.ID != "b" {
			t.Fatalf("粘性命中应恒选 b，实际 %s", acc.ID)
		}
	}
	// 粘性号不可用（冷却）时回落到其它号。
	p.MarkFailure("b", CoolHard, "", "401")
	acc := p.Pick(PickOptions{StickyID: "b"})
	if acc == nil || acc.ID != "a" {
		t.Fatalf("粘性号冷却时应回落到 a，实际 %v", acc)
	}
}

// TestClassifyUpstream 验证上游错误归类。
func TestClassifyUpstream(t *testing.T) {
	cases := []struct {
		status int
		body   string
		want   CoolKind
	}{
		{401, "", CoolHard},
		{403, "", CoolHard},
		{429, "", CoolSoft},
		{500, "", CoolSoft},
		{400, `{"code":11102,"msg":"model not available"}`, CoolSoft},
	}
	for _, c := range cases {
		if got := classifyUpstream(c.status, c.body); got != c.want {
			t.Errorf("classifyUpstream(%d) = %v，期望 %v", c.status, got, c.want)
		}
	}
}

// TestIsModelLevelError 验证模型级错误识别。
func TestIsModelLevelError(t *testing.T) {
	yes := []string{
		"code 11102 service info not found",
		"model not available",
		"unsupported model xx",
		"model_unavailable",
	}
	for _, s := range yes {
		if !isModelLevelError(s) {
			t.Errorf("%q 应判为模型级错误", s)
		}
	}
	no := []string{"401 unauthorized", "rate limit exceeded", ""}
	for _, s := range no {
		if isModelLevelError(s) {
			t.Errorf("%q 不该判为模型级错误", s)
		}
	}
}

// TestStats 验证汇总统计。
func TestStats(t *testing.T) {
	p := testPool(
		mkAcc("a", "A", RegionCN),
		mkAcc("b", "B", RegionCN),
	)
	p.MarkFailure("a", CoolHard, "", "401")
	st := p.Stats()
	if st.Total != 2 {
		t.Fatalf("Total 应为 2，实际 %d", st.Total)
	}
	if st.Cooling != 1 {
		t.Fatalf("Cooling 应为 1，实际 %d", st.Cooling)
	}
	if st.Ready != 1 {
		t.Fatalf("Ready 应为 1，实际 %d", st.Ready)
	}
	if st.MaxPer != 2 {
		t.Fatalf("MaxPer 应为 2，实际 %d", st.MaxPer)
	}
}

// TestSnapshots 验证快照含冷却信息。
func TestSnapshots(t *testing.T) {
	p := testPool(mkAcc("a", "A", RegionCN), mkAcc("b", "B", RegionCN))
	p.MarkFailure("a", CoolHard, "", "401 unauthorized")
	p.MarkFailure("b", CoolSoft, "M3", "11102 model not available")

	snaps := p.Snapshots()
	if len(snaps) != 2 {
		t.Fatalf("应有 2 条快照，实际 %d", len(snaps))
	}
	byID := map[string]Snapshot{}
	for _, s := range snaps {
		byID[s.ID] = s
	}
	if !byID["a"].Cooling || byID["a"].CoolKind != string(CoolHard) {
		t.Errorf("a 应为 hard 冷却：%+v", byID["a"])
	}
	if !byID["b"].Cooling || byID["b"].CoolKind != string(CoolSoft) {
		t.Errorf("b 应为 soft 冷却：%+v", byID["b"])
	}
	if len(byID["b"].ModelBlocks) != 1 || byID["b"].ModelBlocks[0].Model != "M3" {
		t.Errorf("b 应有 M3 模型级冷却：%+v", byID["b"].ModelBlocks)
	}
}

// TestModelCooldownBackoff 验证模型级冷却指数退避且封顶。
func TestModelCooldownBackoff(t *testing.T) {
	p := testPool(mkAcc("a", "A", RegionCN))
	p.MarkFailure("a", CoolSoft, "M", "11102")
	p.mu.RLock()
	first := p.byID["a"].modelBlocks["M"].Until.Sub(time.Now())
	p.mu.RUnlock()

	// 连续再失败：退避应增长。
	for i := 0; i < 5; i++ {
		p.MarkFailure("a", CoolSoft, "M", "11102")
	}
	p.mu.RLock()
	later := p.byID["a"].modelBlocks["M"].Until.Sub(time.Now())
	p.mu.RUnlock()
	if later <= first {
		t.Errorf("退避应递增：%v → %v", first, later)
	}
	// 封顶不超过 modelCoolMax（留 1s 容差）。
	if later > modelCoolMax+time.Second {
		t.Errorf("退避超过封顶：%v > %v", later, modelCoolMax)
	}
}

// TestBetter 验证选优比较逻辑。
func TestBetter(t *testing.T) {
	now := time.Now()
	a := &acctState{inFlight: 0, lastUsed: now.Add(-time.Hour)}
	b := &acctState{inFlight: 1, lastUsed: now}
	if !better(a, b) {
		t.Error("在途少者应优先")
	}
	c := &acctState{inFlight: 0, lastUsed: now.Add(-2 * time.Hour)}
	d := &acctState{inFlight: 0, lastUsed: now.Add(-time.Hour)}
	if !better(c, d) {
		t.Error("同为空闲时应优先更久未用的")
	}
}

// TestExpiringSoonMs 验证续期判定。
func TestExpiringSoonMs(t *testing.T) {
	// 无过期信息：不续期。
	if expiringSoonMs(0, refreshAhead) {
		t.Error("expiresAtMs=0 不该判为临期")
	}
	// 5 分钟后到期，提前量 10 分钟 → 临期。
	if !expiringSoonMs(time.Now().Add(5*time.Minute).UnixMilli(), refreshAhead) {
		t.Error("5 分钟后到期应判为临期")
	}
	// 1 小时后到期 → 不临期。
	if expiringSoonMs(time.Now().Add(time.Hour).UnixMilli(), refreshAhead) {
		t.Error("1 小时后到期不该判为临期")
	}
}

// 防止未使用导入（math 仅用于下面被跳过的辅助断言时保留）。
var _ = math.MaxInt64

// TestBalanceCooldownLongerThanAuth 验证余额不足（402）的退避比凭证失效更久。
//
// 语义依据：余额要靠签到/充值回血，恢复慢；若按短冷却反复打它，
// 每个请求都会先命中这些空号，白白浪费换号次数（实测在 7/9 空号时
// 固定 4 次换号会出现「明明有可用号却报失败」）。
func TestBalanceCooldownLongerThanAuth(t *testing.T) {
	if defaultCooldownBalance <= defaultCooldownAuth {
		t.Fatalf("余额冷却(%v)应长于凭证冷却(%v)", defaultCooldownBalance, defaultCooldownAuth)
	}
	p := testPool(mkAcc("a", "A", RegionCN), mkAcc("b", "B", RegionCN))
	p.MarkFailure("a", CoolBalance, "", "HTTP 402 insufficient_balance_error")
	p.MarkFailure("b", CoolHard, "", "HTTP 401 unauthorized")

	p.mu.RLock()
	aUntil := p.byID["a"].cooldownUntil
	bUntil := p.byID["b"].cooldownUntil
	aKind := p.byID["a"].coolKind
	p.mu.RUnlock()

	if aKind != CoolBalance {
		t.Errorf("a 冷却类型应为 balance，实际 %s", aKind)
	}
	if !aUntil.After(bUntil) {
		t.Errorf("余额冷却截止(%v)应晚于凭证冷却(%v)", aUntil, bUntil)
	}
}

// TestClassifyBalance 验证 402 归类为余额冷却而非凭证冷却。
func TestClassifyBalance(t *testing.T) {
	body := `{"type":"error","error":{"type":"insufficient_balance_error","message":"insufficient balance (1008)"}}`
	if got := classifyUpstream(402, body); got != CoolBalance {
		t.Fatalf("402 应归为 CoolBalance，实际 %s", got)
	}
}

// TestMaxAttemptsScalesWithPool 验证换号次数随号池规模放大。
func TestMaxAttemptsScalesWithPool(t *testing.T) {
	small := testPool(mkAcc("a", "A", RegionCN), mkAcc("b", "B", RegionCN))
	if n := small.maxAttemptsFor(nil); n < MaxAttempts {
		t.Errorf("小池换号次数应不少于 %d，实际 %d", MaxAttempts, n)
	}
	// 9 个号的池子：应能试到至少 9 个（但封顶 10）。
	var accs []*Account
	for i := 0; i < 9; i++ {
		accs = append(accs, mkAcc(string(rune('a'+i)), "L", RegionCN))
	}
	big := testPool(accs...)
	n := big.maxAttemptsFor(nil)
	if n < 9 {
		t.Errorf("9 号池应允许多试（≥9），实际 %d", n)
	}
	if n > 10 {
		t.Errorf("换号次数应封顶 10，实际 %d", n)
	}
}

// TestAvailableIDs 验证粘性路由用的可用列表。
func TestAvailableIDs(t *testing.T) {
	p := testPool(
		mkAcc("a", "A", RegionGlobal),
		mkAcc("b", "B", RegionGlobal),
		mkAcc("c", "C", RegionGlobal),
	)
	ids := p.AvailableIDs("")
	if len(ids) != 3 {
		t.Fatalf("应有 3 个可用账号，实际 %d：%v", len(ids), ids)
	}
	// 冷却中的账号要排除（粘性校验依赖这个语义）。
	p.MarkFailure("a", CoolHard, "", "401")
	ids = p.AvailableIDs("")
	if len(ids) != 2 {
		t.Fatalf("冷却后应剩 2 个，实际 %d：%v", len(ids), ids)
	}
	for _, id := range ids {
		if id == "a" {
			t.Error("冷却中的 a 不该出现在可用列表")
		}
	}
	// 模型级冷却：只排除该模型，其他模型仍可用。
	p.MarkFailure("b", CoolSoft, "M3", "11102 model not available")
	if ids := p.AvailableIDs("M3"); len(ids) != 1 {
		t.Errorf("M3 上应只剩 1 个可用，实际 %v", ids)
	}
	if ids := p.AvailableIDs("M4"); len(ids) != 2 {
		t.Errorf("M4 上应有 2 个可用（b 仅 M3 冷却），实际 %v", ids)
	}
}

// TestStickySurvivesRepeatedPicks 验证同一粘性号在多轮请求中保持不变。
//
// 这是缓存命中的前提：上游 prompt cache 按账号隔离，若每轮换号，
// 缓存永远打不中（实测表现为「日志一直在轮号」）。
func TestStickySurvivesRepeatedPicks(t *testing.T) {
	p := testPool(
		mkAcc("a", "A", RegionGlobal),
		mkAcc("b", "B", RegionGlobal),
		mkAcc("c", "C", RegionGlobal),
	)
	// 模拟同一会话连续 30 轮请求：每次都带同一个 StickyID。
	for i := 0; i < 30; i++ {
		acc := p.Pick(PickOptions{StickyID: "b", Model: "M3"})
		if acc == nil {
			t.Fatalf("第 %d 轮选号失败", i)
		}
		if acc.ID != "b" {
			t.Fatalf("第 %d 轮选到了 %s，粘性失效（应恒为 b）——会导致上游缓存打散", i, acc.ID)
		}
		// 模拟请求占用后归还（真实链路每轮都会 Acquire/Release）。
		p.mu.Lock()
		p.byID["b"].inFlight++
		p.mu.Unlock()
		p.Release("b")
	}
}
