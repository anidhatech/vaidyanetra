import { Route, Routes } from "react-router-dom";
import Layout from "@/components/layout/Layout";
import ProtectedRoute from "@/components/auth/ProtectedRoute";
import LandingPage from "@/pages/landing/LandingPage";
import LoginPage from "@/pages/LoginPage";
import Dashboard from "@/pages/Dashboard";
import DocumentUpload from "@/pages/DocumentUpload";
import AnonymizationView from "@/pages/AnonymizationView";
import SummarizationPanel from "@/pages/SummarizationPanel";
import ValidationPanel from "@/pages/ValidationPanel";
import ComparisonViewer from "@/pages/ComparisonViewer";
import ReportPage from "@/pages/ReportPage";
import AuditLog from "@/pages/AuditLog";

export default function App() {
  return (
    <Routes>
      {/* Public routes */}
      <Route path="/landing" element={<LandingPage />} />
      <Route path="/login" element={<LoginPage />} />

      {/* Protected routes — any authenticated user */}
      <Route element={<ProtectedRoute />}>
        <Route element={<Layout />}>
          <Route index element={<Dashboard />} />
          <Route path="report" element={<ReportPage />} />
        </Route>
      </Route>

      {/* Protected routes — admin, regulatory_officer, reviewer */}
      <Route
        element={
          <ProtectedRoute
            roles={["admin", "regulatory_officer", "reviewer"]}
          />
        }
      >
        <Route element={<Layout />}>
          <Route path="upload" element={<DocumentUpload />} />
          <Route path="anonymize" element={<AnonymizationView />} />
          <Route path="summarize" element={<SummarizationPanel />} />
          <Route path="validate" element={<ValidationPanel />} />
          <Route path="compare" element={<ComparisonViewer />} />
        </Route>
      </Route>

      {/* Protected routes — admin + auditor only */}
      <Route element={<ProtectedRoute roles={["admin", "auditor"]} />}>
        <Route element={<Layout />}>
          <Route path="audit" element={<AuditLog />} />
        </Route>
      </Route>
    </Routes>
  );
}
