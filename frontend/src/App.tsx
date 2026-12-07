import { BrowserRouter, Link, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AuthProvider } from "./contexts/AuthContext";
import { ToastProvider } from "./components/Toast";
import { AppLayout } from "./layouts/AppLayout";
import { HomePage } from "./pages/HomePage";
import { SearchPage } from "./pages/SearchPage";
import { QuestionsPage } from "./pages/QuestionsPage";
import { QuestionPage } from "./pages/QuestionPage";
import { AskPage } from "./pages/AskPage";
import { LoginPage, RegisterPage, ResetPasswordPage } from "./pages/AuthPages";
import { NotificationsPage, ProfilePage } from "./pages/ProfilePage";
import { AdminPage } from "./pages/AdminPage";

const qc = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } } });

export default function App() {
  return (
    <QueryClientProvider client={qc}>
      <AuthProvider>
        <ToastProvider>
        <BrowserRouter>
          <Routes>
            <Route element={<AppLayout />}>
              <Route index element={<HomePage />} />
              <Route path="search" element={<SearchPage />} />
              <Route path="questions" element={<QuestionsPage />} />
              <Route path="questions/:id" element={<QuestionPage />} />
              <Route path="ask" element={<AskPage />} />
              <Route path="login" element={<LoginPage />} />
              <Route path="register" element={<RegisterPage />} />
              <Route path="reset-password" element={<ResetPasswordPage />} />
              <Route path="users/:id" element={<ProfilePage />} />
              <Route path="notifications" element={<NotificationsPage />} />
              <Route path="admin" element={<AdminPage />} />
              <Route path="*" element={<p className="py-20 text-center">الصفحة غير موجودة. <Link to="/" className="text-teal">العودة للرئيسية</Link></p>} />
            </Route>
          </Routes>
        </BrowserRouter>
        </ToastProvider>
      </AuthProvider>
    </QueryClientProvider>
  );
}
